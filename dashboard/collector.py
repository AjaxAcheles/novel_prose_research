"""Bounded snapshots of the files written by the harness and Telegram bot."""
import collections
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time
import json

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
ROUND_ID = re.compile(r"round-(\d{6})")
BRANCH = re.compile(r"[a-z][a-z0-9_-]{0,59}")
PAIR_ID = re.compile(r"[a-f0-9]{20}")
TOKEN = re.compile(r"\d{8,}:[A-Za-z0-9_-]{25,}")
AUTH = re.compile(
    r"(?im)(\bauthorization\s*[:=]\s*(?:(?:bearer|basic)\s+)?|"
    r"\bbearer\s+)[A-Za-z0-9+/_.=~-]+"
)
SECRET = re.compile(
    r"""(?im)(["']?\b(?:telegram_bot_token|[\w-]*(?:api[_-]?key|auth[_-]?token|"""
    r"""access[_-]?token|password|client[_-]?secret|private[_-]?key))["']?\s*[:=]\s*)"""
    r"""(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;]+)"""
)
PROVIDER_KEY = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b")
PRIVATE_KEY = re.compile(r"-----BEGIN [^-\r\n]*PRIVATE KEY-----[\s\S]*?(?:-----END [^-\r\n]*PRIVATE KEY-----|\Z)")
MAPPING = re.compile(
    r"""(?ix)\b(?:candidate_side|comparison_side|candidate_id|comparison_id|recipe_name|"""
    r"""human_gold|(?:side\s+)?[ab]\s*(?:[:=]|->|→|\bis\b)|"""
    r"""(?:candidate|comparison)\s*(?:[:=]|->|→|\bis\b)\s*(?:side\s+)?[ab]\b)"""
)
PAIR_CONTEXT = re.compile(r"\b(?:batch|pair|telegram|callback)\b|(?:batch|pair)[_-]id", re.I)
RESEARCH = {
    "research_log": "sandbox/RESEARCH_LOG.md",
    "north_star": "sandbox/NORTH_STAR.md",
    "pipeline": "sandbox/pipeline.py",
}
LOGS = {source: f"runs/logs/prose-{source}.log" for source in ("harness", "bot")}
SERVICE_NAMES = ("prose-harness.service", "prose-bot.service")
NUMBERS = ("fidelity", "blind_win_rate", "style", "efficiency", "composite", "llm_calls", "local_cpu_seconds")
COLUMNS = ("timestamp", "experiment", "mode", "split", "scene_id", "gate", *NUMBERS, "decision")
BRANCH_FIELDS = (
    "hypothesis", "family", "stage", "scenes", "passed", "pass_rate", "composite",
    "draft_win_rate", "champion_win_rate", "mean_edit_ratio", "unchanged_rate", "noop",
    "llm_calls", "local_cpu_seconds", "planned_llm_calls",
)
STAGE_NAMES = {"mini-dev": "Mini-Dev Screening", "full-dev": "Full Dev", "held-out": "Held-Out Test"}


def redact(text):
    text = PRIVATE_KEY.sub("[REDACTED]", text)
    text = TOKEN.sub("[REDACTED]", text)
    text = AUTH.sub(r"\1[REDACTED]", text)
    text = SECRET.sub(r"\1[REDACTED]", text)
    return PROVIDER_KEY.sub("[REDACTED]", text)


def number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def average(values):
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def mapping_line(line, pending):
    identifiers = set(re.findall(r"(?<![a-f0-9])[a-f0-9]{20}(?![a-f0-9])", line, re.I))
    matched = [pending[key.lower()] for key in identifiers if key.lower() in pending]
    if matched:
        return bool(MAPPING.search(line) or any(
            value and re.search(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", line, re.I)
            for names in matched for value in names
        ))
    # An explicit Telegram mapping with an unrecognized identifier can race a queue write.
    return bool(PAIR_CONTEXT.search(line) and MAPPING.search(line) and (
        not identifiers or re.search(r"(?:candidate|comparison)_side|\b[ab]\s*[:=→]", line, re.I)
    ))


def public_text(text, pending):
    output = []
    context = ""
    for line in text.splitlines(keepends=True):
        continuation = context and line.startswith((" ", "\t"))
        if mapping_line(line, pending) or (continuation and mapping_line(context + line, pending)):
            prefix = line[:1] if line.startswith(("+", "-")) else ""
            output.append(prefix + "[Pending review mapping withheld]" + ("\n" if line.endswith("\n") else ""))
        else:
            output.append(line)
        if not continuation:
            context = line if any(identifier in pending for identifier in PAIR_ID.findall(line.lower())) else ""
    return redact("".join(output))


def parse_experiments(text):
    # Writers append one record per line. Defer the unterminated line even if it parses.
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    if not lines:
        return []
    try:
        header = next(csv.reader([lines[0]], delimiter="\t", strict=True))
    except (csv.Error, StopIteration):
        return []
    if not set(COLUMNS).issubset(header) or len(header) != len(set(header)):
        return []
    rows = []
    for line in lines[1:]:
        try:
            fields = next(csv.reader([line], delimiter="\t", strict=True))
        except csv.Error:
            continue
        if len(fields) != len(header):
            continue
        record = dict(zip(header, fields))
        if not all(record[key] for key in ("timestamp", "experiment", "scene_id", "split", "gate")):
            continue
        row = {key: number(record[key]) if key in NUMBERS else record[key] for key in COLUMNS}
        rows.append(row)
    return rows


def parse_time(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00").replace(",", ".")).timestamp()
    except (AttributeError, ValueError, OverflowError, OSError):
        return None


ROUND_LINE = re.compile(r"Novel prose round (\d+) \((parallel|sequential)\)", re.I)
ROUND_DONE = re.compile(r"Round (\d+) complete\.", re.I)
WAIT = re.compile(r"\bretrying in\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b", re.I)
LOG_TIME = re.compile(r"^\[?(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?)")


def quota_wait(lines, mtime, now=None):
    now = time.time() if now is None else now
    for line in reversed(lines):
        if re.search(r"Novel prose round|Round \d+ complete|Stage [123]|resum(?:ed|ing)|Codex-only research", line, re.I):
            return None
        match = WAIT.search(line)
        if not match:
            continue
        stamp = LOG_TIME.match(line)
        start = parse_time(stamp[1]) if stamp else mtime
        seconds = number(match[1])
        if start is None or not start or seconds is None:
            return None
        deadline = start + seconds
        return {"seconds": seconds, "started_at": start, "eta": deadline,
                "remaining": max(0, math.ceil(deadline - now)), "estimated": not bool(stamp)}
    return None


def feedback_votes(text):
    latest = {}
    for line in text.splitlines(keepends=True):
        if not line.endswith("\n"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "vote":
            continue
        pair, side, selection = (record.get(key) for key in ("pair_id", "candidate_side", "selection"))
        if not isinstance(pair, str) or not PAIR_ID.fullmatch(pair):
            continue
        if side not in ("A", "B") or selection not in ("A", "B", "tie", "skip"):
            continue
        preference = selection if selection in ("tie", "skip") else ("candidate" if selection == side else "other")
        if record.get("preference") == preference:
            latest[pair] = record
    return latest


def scene_book(scene):
    identifier = scene.rsplit("/", 1)[-1].split("__", 1)[0]
    return identifier.partition("-")[2].replace("-", " ").title() or identifier


def plain_fields(data, keys):
    if not isinstance(data, dict):
        return {}
    return {key: data[key] for key in keys if key in data and (
        data[key] is None or isinstance(data[key], (str, int, float, bool))
    )}


def command_output(*args):
    try:
        return subprocess.check_output(args, text=True, timeout=1.5, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return ""


def services():
    props = ("Id", "LoadState", "ActiveState", "SubState", "MainPID", "ExecMainStartTimestamp",
             "ExecMainStartTimestampMonotonic", "MemoryCurrent", "CPUUsageNSec", "ControlGroup")
    output = command_output("systemctl", "--user", "show", "--property=" + ",".join(props), *SERVICE_NAMES)
    inhibitors = command_output("systemd-inhibit", "--list", "--no-legend", "--no-pager")
    inhibition_pids = set()
    for line in inhibitors.splitlines():
        match = re.match(r'^\s*(?:"[^"]*"|.*?)\s+\d+\s+\S+\s+(\d+)\s+\S+\s+(\S+)', line)
        if match and set(match[2].split(":")) & {"sleep", "idle"}:
            inhibition_pids.add(int(match[1]))
    blocks = {}
    for block in output.split("\n\n"):
        attrs = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if attrs.get("Id"):
            blocks[attrs["Id"]] = attrs
    result = {}
    for service in SERVICE_NAMES:
        data = blocks.get(service, {})
        main = int(number(data.get("MainPID")) or 0)
        started = number(data.get("ExecMainStartTimestampMonotonic"))
        group = data.get("ControlGroup", "")
        pids = set()
        if group.startswith("/user.slice/") and group.endswith("/" + service):
            try:
                pids = {int(pid) for pid in (Path("/sys/fs/cgroup") / group[1:] / "cgroup.procs").read_text().split()}
            except (OSError, ValueError):
                pass
        if main:
            pids.add(main)
        result[service] = {
            "state": data.get("ActiveState", "unknown"), "load": data.get("LoadState", "unknown"),
            "substate": data.get("SubState", "unknown"), "pid": main or None,
            "worker_pids": sorted(pids - {main}), "started": data.get("ExecMainStartTimestamp") or None,
            "uptime": max(0, int(time.monotonic() - started / 1e6)) if started and main else None,
            "memory_bytes": number(data.get("MemoryCurrent")), "cpu_ns": number(data.get("CPUUsageNSec")),
            "sleep_inhibited": bool(pids & inhibition_pids) if inhibitors and pids else None,
        }
    return result


class Collector:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.cache = {}

    def _open(self, relative):
        parts = Path(relative).parts
        if not parts or any(part in (".", "..", "/") for part in parts):
            raise OSError("Invalid artifact path")
        path = self.root.joinpath(*parts)
        if not path.resolve().is_relative_to(self.root):
            raise OSError("Artifact outside workspace")
        flags = os.O_RDONLY | os.O_NOFOLLOW
        fd = os.open(self.root, flags | os.O_DIRECTORY)
        try:
            for part in parts[:-1]:
                child = os.open(part, flags | os.O_DIRECTORY, dir_fd=fd)
                os.close(fd)
                fd = child
            file_fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=fd)
            file_info = os.fstat(file_fd)
            if not stat.S_ISREG(file_info.st_mode) or file_info.st_nlink != 1:
                os.close(file_fd)
                raise OSError("Artifact is not a regular file")
            return os.fdopen(file_fd, "rb")
        finally:
            os.close(fd)

    def _read(self, path, limit, parse, tail=False):
        key = (str(path), limit, tail, parse)
        try:
            with self._open(path) as stream:
                info = os.fstat(stream.fileno())
                signature = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
                with self.lock:
                    old = self.cache.get(key)
                    if old and old[0] == signature:
                        return old[1], info.st_mtime
                offset = max(0, info.st_size - limit) if tail else 0
                stream.seek(offset)
                data = stream.read(min(limit + 1, info.st_size - offset))
                if not tail and len(data) > limit:
                    return None, info.st_mtime
                if offset:
                    data = data.partition(b"\n")[2]
                result = parse(data.decode("utf-8", errors="replace"))
                with self.lock:
                    if len(self.cache) >= 8192:
                        self.cache.pop(next(iter(self.cache)))
                    self.cache[key] = signature, result
                return result, info.st_mtime
        except (OSError, ValueError, RuntimeError, RecursionError):
            return None, None

    def _json(self, path):
        value, _ = self._read(path, 4_000_000, json.loads)
        return value if isinstance(value, dict) else {}

    def _text(self, path, limit=1_000_000):
        return self._read(path, limit, str)[0]

    def _children(self, path, pattern, directories=False):
        try:
            base = self.root / path
            if base.resolve() != base:
                return []
            return sorted(entry.relative_to(self.root) for entry in base.iterdir()
                          if pattern.fullmatch(entry.name) and not entry.is_symlink()
                          and (entry.is_dir() if directories else entry.is_file()))
        except (OSError, ValueError, RuntimeError):
            return []

    def _fresh(self, key, build, ttl=2):
        with self.lock:
            now = time.monotonic()
            old = self.cache.get(key)
            if old and now - old[0] < ttl:
                return old[1]
            result = build()
            self.cache[key] = now, result
            return result

    def _reviews(self):
        def build():
            feedback = self._read("runs/human_feedback.jsonl", 12_000_000, feedback_votes)[0] or {}
            pending = {}
            for path in self._children("runs/hitl_queue", re.compile(r"[a-f0-9]{20}\.json")):
                if path.stem not in feedback or feedback[path.stem]["preference"] == "skip":
                    data = self._json(path)
                    pending[path.stem] = tuple(
                        value for key in ("candidate_id", "comparison_id", "recipe_name")
                        if isinstance(value := data.get(key), str)
                    )
            votes = [row for row in feedback.values() if row["preference"] != "skip"]
            comparable = [row for row in votes if row.get("judge_preference") in ("candidate", "other", "tie")]
            agree = sum(row["preference"] == row["judge_preference"] for row in comparable)
            stats = {"pending_pairs": len(pending), "estimated_pending_batches": math.ceil(len(pending) / 4),
                     "votes": len(votes), "comparable_votes": len(comparable), "agreements": agree,
                     "agreement_pct": 100 * agree / len(comparable) if comparable else None}
            return pending, stats
        # Read the small queue for each public projection so an earlier queue state cannot
        # delay discovering new IDs. File parsing is cached by inode and write timestamps.
        return build()

    def hitl(self):
        pending, stats = self._reviews()
        return stats | {"calibration": public_text(self._text("runs/human_calibration.md") or "", pending)}

    def research(self):
        pending, _ = self._reviews()
        return {key: public_text(self._text(path) or "", pending) for key, path in RESEARCH.items()}

    def log_lines(self, source, tail=500):
        path = LOGS[source]
        text, mtime = self._read(path, 768_000, str, tail=True)
        if not text:
            return [], mtime
        complete = text.rpartition("\n")[0]
        if "\n" not in text:
            return [], mtime
        pending, _ = self._reviews()
        return public_text(complete + "\n", pending).splitlines()[-tail:], mtime

    def _round_paths(self):
        paths = []
        for run in self._children("runs/novel_prose", RUN_ID, directories=True):
            paths.extend(self._children(run, ROUND_ID, directories=True))
        return paths

    def _evaluations(self, base):
        data = []
        for split in ("dev", "test"):
            for path in self._children(base / split, re.compile(r"[A-Za-z0-9][\w.-]{0,100}\.json")):
                row = self._json(path)
                if row:
                    data.append((split, row))
        return data

    def _metrics(self, evaluations):
        rows = [row for _, row in evaluations]
        judges = [row["judge"] for row in rows if isinstance(row.get("judge"), dict)]
        results = [row["result"] for row in rows if isinstance(row.get("result"), dict)]
        edit = [number(row.get("edit_ratio")) for row in rows]
        comparisons = collections.defaultdict(list)
        for judge in judges:
            for name, value in (judge.get("comparisons") or {}).items() if isinstance(judge.get("comparisons"), dict) else ():
                if name in ("draft", "ai_draft", "champion", "human", "human_gold") and isinstance(value, dict):
                    label = {"draft": "ai_draft", "human": "human_gold"}.get(name, name)
                    comparisons[label].append(number(value.get("score")))
        calls = [number(row.get("llm_calls")) for row in results]
        cpu = [number(row.get("local_cpu_seconds")) for row in results]
        styles = [judge["style"] for judge in judges if isinstance(judge.get("style"), dict)]
        return {
            "evaluated": len(rows), "gates": dict(collections.Counter(
                str(judge.get("gate", "unknown")) for judge in judges
            )),
            "passed": sum(judge.get("gate") == "passed" for judge in judges) if judges else None,
            "fidelity": average(number(judge.get("fidelity")) for judge in judges),
            "style": average(number(style.get("score")) for style in styles),
            "stylometrics": {key: val for key in (
                "sentence_burstiness", "paragraph_rhythm", "dialogue_ratio",
                "repeated_openers", "cliche_density", "lexical_diversity"
            ) if (val := average(number(style["measured"].get(key)) for style in styles
                                if isinstance(style.get("measured"), dict))) is not None},
            "comparisons": {name: average(scores) for name, scores in comparisons.items()},
            "llm_calls": sum(x for x in calls if x is not None) if any(x is not None for x in calls) else None,
            "local_cpu_seconds": sum(x for x in cpu if x is not None) if any(x is not None for x in cpu) else None,
            "max_llm_calls": max((x for x in calls if x is not None), default=None),
            "max_cpu_seconds": max((x for x in cpu if x is not None), default=None),
            "mean_edit_ratio": average(edit),
        }

    def _round(self, path):
        summary = self._json(path / "summary.json")
        snapshot = self._json(path / "snapshot.json")
        mini = self._json(path / "mini-dev.json")
        dev = summary.get("dev")
        branches = {child.name for child in self._children(path, BRANCH, directories=True)
                    if self._json(child / "proposal.json") or (self.root / child / "pipeline.diff").is_file()}
        recipes = {child.stem: self._json(child) for child in self._children(
            path / "recipes", re.compile(r"[a-z][a-z0-9_-]{0,59}\.json"))}
        branches.update(recipes)
        scores = {key: value for key, value in dev.items() if BRANCH.fullmatch(key) and isinstance(value, dict)} if isinstance(dev, dict) else {}
        branches.update(scores)
        branches.update(key for key in mini if BRANCH.fullmatch(key))
        if isinstance(dev, list):
            for row in dev:
                if not isinstance(row, dict):
                    continue
                match = next((key for key, value in recipes.items() if value == row.get("recipe")), None)
                if match:
                    scores[match] = row | {"stage": "full-dev"}
        candidates = []
        selected = summary.get("selected")
        for branch in sorted(branches):
            base = path / branch
            proposal = plain_fields(self._json(base / "proposal.json"), BRANCH_FIELDS)
            recipe = plain_fields(recipes.get(branch), ("name", "family"))
            score = plain_fields(scores.get(branch), BRANCH_FIELDS)
            evaluations = self._evaluations(base / "evaluations")
            evaluations += self._evaluations(path / "evaluations" / branch)
            metrics = self._metrics([(split, row) for split, row in evaluations if split == "dev"])
            candidate = recipe | proposal | {key: value for key, value in metrics.items() if value is not None} | score
            candidate.setdefault("hypothesis", recipe.get("name"))
            candidate.setdefault("family", branch.rsplit("-", 1)[0])
            candidate["branch"] = branch
            candidate["mini_dev"] = plain_fields(mini.get(branch), BRANCH_FIELDS)
            candidate["has_diff"] = bool(self._children(base, re.compile(r"pipeline\.diff")))
            candidate["outcome"] = ("noop" if candidate.get("noop") else
                                    ("promoted" if summary.get("promoted") else "selected parent") if selected == branch else
                                    "rejected" if summary else "in progress")
            candidate["test_metrics"] = self._metrics([(split, row) for split, row in evaluations if split == "test"])
            candidates.append(candidate)
        scenes = sorted({scene for split in ("dev", "test") for scene in (
            snapshot.get(split) if isinstance(snapshot.get(split), list) else []
        ) if isinstance(scene, str)})
        try:
            updated = (self.root / path).stat().st_mtime
        except OSError:
            updated = 0
        return {"run_id": path.parent.name, "round_id": path.name, "round": int(ROUND_ID.fullmatch(path.name)[1]),
                "mode": summary.get("mode") or snapshot.get("mode"), "complete": bool(summary),
                "selected": selected if isinstance(selected, str) else None, "promoted": summary.get("promoted") is True,
                "held_out": plain_fields(summary.get("held_out"), BRANCH_FIELDS),
                "champion": plain_fields(summary.get("champion"), (*BRANCH_FIELDS, "name", "round_id")),
                "candidates": candidates, "scenes": scenes, "updated": updated}

    def _rounds(self):
        def build():
            values = []
            for path in self._round_paths():
                parsed = self._round(path) if not (summary := self._json(path / "summary.json")) else self._completed_round(path, summary)
                values.append(parsed)
            return sorted(values, key=lambda row: (row["updated"], row["run_id"], row["round"]), reverse=True)
        return self._fresh("rounds", build)

    def _completed_round(self, path, summary):
        key = ("complete", path)
        previous = self.cache.get(key)
        if previous and previous[0] is summary:
            return previous[1]
        value = self._round(path)
        self.cache[key] = summary, value
        return value

    def rounds(self):
        pending, _ = self._reviews()
        return {"rounds": clean_payload(self._rounds(), pending)}

    def diff(self, run_id, round_id, branch):
        if not (RUN_ID.fullmatch(run_id) and ROUND_ID.fullmatch(round_id) and BRANCH.fullmatch(branch)):
            return None
        text = self._text(f"runs/novel_prose/{run_id}/{round_id}/{branch}/pipeline.diff", 2_000_000)
        return public_text(text, self._reviews()[0]) if text is not None else None

    def experiments(self):
        rows = self._read("sandbox/EXPERIMENTS.tsv", 32_000_000, parse_experiments)[0] or []
        matrix = {}
        for row in rows:
            cell = matrix.setdefault(row["scene_id"], {})
            cell[row["experiment"]] = {"composite": row["composite"], "gate": row["gate"], "decision": row["decision"]}
        scene_ids = set(matrix) | {scene for round_ in self._rounds() for scene in round_["scenes"]}
        scenes = [{"id": scene, "book": scene_book(scene), "split": scene.split("/", 1)[0]}
                  for scene in sorted(scene_ids)]
        return clean_payload({"rows": rows, "matrix": matrix, "scenes": scenes,
                              "candidates": sorted({row["experiment"] for row in rows})}, self._reviews()[0])

    def overview(self, bind):
        states = self._fresh("services", services, ttl=3)
        active = states["prose-harness.service"]["state"] == "active"
        lines, mtime = self.log_lines("harness")
        rounds = self._rounds()
        current = rounds[0] if rounds else {}
        recent = "\n".join(lines)
        starts = list(ROUND_LINE.finditer(recent))
        events = lines
        if starts:
            start = starts[-1]
            run_paths = re.findall(r"runs/novel_prose/([\w-]+)/round-\d{6}/summary\.json", recent[:start.start()])
            matching = [row for row in rounds if row["round"] == int(start[1])]
            if matching and (not current or current["round"] != int(start[1])):
                current = next((row for row in matching if run_paths and row["run_id"] == run_paths[-1]), matching[0])
            events = recent[start.end():].splitlines()
            current = current | {"round": int(start[1]), "mode": start[2].lower()}
            if not matching:
                current |= {"run_id": run_paths[-1] if run_paths else None, "candidates": [], "complete": False}
        quota = quota_wait(events, mtime)
        stage, progress = self._stage(current, events, quota)
        if not active:
            quota = None
        rounds_candidates = [c for rnd in rounds for c in rnd["candidates"]]
        promoted = [rnd for rnd in rounds if rnd["promoted"]]
        rows = self._read("sandbox/EXPERIMENTS.tsv", 32_000_000, parse_experiments)[0] or []
        champion = next((n for rnd in promoted if (n := number(rnd["held_out"].get("composite"))) is not None), None)
        if champion is None:
            champion = next((row["composite"] for row in reversed(rows) if row["decision"] == "champion"), None)
        return {"services": states, "current": {"run_id": current.get("run_id"), "round": current.get("round"),
                "mode": current.get("mode"), "stage": stage, "progress": progress, "live": active},
                "quota": quota, "bind": bind, "kpis": {
                    "champion": champion, "mini_dev": self._best(rounds_candidates, "mini-dev"),
                    "full_dev": self._best(rounds_candidates, "full-dev"), "rounds": len(rounds),
                    "evaluations": len(rows),
                    "noops": sum(candidate.get("noop") is True for candidate in rounds_candidates),
                    "promoted": len(promoted), "pending_reviews": self._reviews()[1]["pending_pairs"],
                }}

    @staticmethod
    def _best(candidates, stage):
        results = [c.get("mini_dev") or c for c in candidates] if stage == "mini-dev" else candidates
        return max((n for c in results if c.get("stage") == stage
                    and not c.get("noop") and (n := number(c.get("composite"))) is not None), default=None)

    @staticmethod
    def _stage(current, lines, quota):
        if quota and quota["remaining"]:
            return "Quota Cooldown", None
        if current.get("complete") or any(ROUND_DONE.search(line) for line in lines):
            return "Round Complete", None
        held_out_count = max((c["test_metrics"]["evaluated"] for c in current.get("candidates", [])), default=0)
        if held_out_count:
            return STAGE_NAMES["held-out"], [min(held_out_count, 8), 8]
        for line in reversed(lines):
            match = re.search(r"\bStage ([123])\b|\b(held[- ]out|full[- ]dev|mini[- ]dev)\b", line, re.I)
            if match:
                label = {"1": "mini-dev", "2": "full-dev", "3": "held-out"}.get(match[1])
                label = label or match[2].lower().replace(" ", "-")
                count = re.search(r"(\d+)\s*/\s*(\d+)", line)
                if count:
                    return STAGE_NAMES[label], [int(count[1]), int(count[2])]
                candidate = next((item for item in current.get("candidates", [])
                                  if item["branch"] in line), None)
                expected = {"mini-dev": 6, "full-dev": 20, "held-out": 8}[label]
                count = candidate.get("evaluated") if candidate else None
                return STAGE_NAMES[label], [min(count, expected), expected] if isinstance(count, int) else None
        return ("Proposing" if current.get("round") else "Waiting for research data"), None


def clean_payload(value, pending=None):
    """Scrub strings before encoding so redaction cannot invalidate JSON syntax."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return redact(value) if pending is None else public_text(value, pending)
    if isinstance(value, dict):
        return {redact(key): clean_payload(item, pending) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_payload(item, pending) for item in value]
    return value
