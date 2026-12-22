"""Independent asyncio Telegram A/B reviewer. Run with python -m telegram_hitl.bot."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import secrets
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from telegram_hitl.html_builder import build_html

WORKSPACE = Path(__file__).resolve().parents[1]
VOTES = ("A", "A+", "B", "B+", "Tie", "Skip")


def _atomic(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _load_env() -> dict:
    env = {}
    path = WORKSPACE / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key.strip().startswith("TELEGRAM_"):
                env[key.strip()] = value.strip().strip("\"'")
    return env | {key: value for key, value in os.environ.items() if key.startswith("TELEGRAM_")}


class TelegramError(RuntimeError):
    def __init__(self, message, retry_after=15):
        super().__init__(message)
        self.retry_after = retry_after


class Telegram:
    def __init__(self, token):
        if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
            raise ValueError("Set TELEGRAM_BOT_TOKEN to your BotFather token")
        self.base = "https://api.telegram.org/bot" + token + "/"

    async def call(self, method, data, *, document=None):
        return await asyncio.to_thread(self._request, method, data, document)

    def _request(self, method, data, document):
        if document is None:
            body = json.dumps(data).encode()
            content_type = "application/json"
        else:
            boundary = "review-" + secrets.token_hex(12)
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                     for k, v in data.items()]
            parts.extend((
                (f'--{boundary}\r\nContent-Disposition: form-data; name="document"; '
                 'filename="scene-review.html"\r\nContent-Type: text/html; charset=utf-8\r\n\r\n').encode(),
                document.read_bytes(), f"\r\n--{boundary}--\r\n".encode(),
            ))
            body = b"".join(parts)
            content_type = f"multipart/form-data; boundary={boundary}"
        request = Request(self.base + method, data=body, headers={"Content-Type": content_type})
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.load(response)
        except HTTPError as error:
            try:
                payload = json.load(error)
            except (OSError, ValueError):
                raise TelegramError(f"{method} failed with HTTP {error.code}") from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise TelegramError(f"{method} network response unavailable") from None
        if not payload.get("ok"):
            raise TelegramError(f"{method} rejected by Telegram ({payload.get('error_code', 'unknown')})",
                                int(payload.get("parameters", {}).get("retry_after") or 15))
        return payload.get("result")


def public_pair(row, candidate_side):
    def side(letter):
        return row["candidate" if letter == candidate_side else "comparison"]

    return {key: row[key] for key in ("scene_id", "context_before", "context_after", "outline") if key in row} | {
        "A": side("A"), "B": side("B"),
    }


def _feedback(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def calibrate(log: Path, destination: Path) -> None:
    rows = _feedback(log)
    latest = {}
    notes = []
    for row in rows:
        pair_path = log.parent / "hitl_queue" / f'{row["pair_id"]}.json'
        role = row.get("calibration_role")
        if not role and pair_path.is_file():
            role = json.loads(pair_path.read_text()).get("calibration_role")
        if row.get("split") == "test" or role in {"verification", "drift"}:
            continue
        if row["type"] == "vote":
            latest[row["pair_id"]] = row
        if row["type"] == "note":
            notes.append(row["note"])
    votes = [r for r in latest.values() if r["preference"] != "skip"]
    comparable = [r for r in votes if r.get("judge_preference") in ("candidate", "other", "tie")]
    agreement = sum(r["preference"] == r["judge_preference"] for r in comparable)
    lines = ["# Human reading preferences", "",
             f"Recorded decisions: {len(votes)}. Judge agreement: {agreement}/{len(comparable)} comparable decisions.",
             "", "## Reader notes", ""]
    lines.extend(f"> {line}" for note in notes[-30:] for line in (note.splitlines() + [""]))
    if not notes:
        lines.append("No free-text preferences recorded yet.")
    initial = [row for row in votes if row.get("calibration")]
    lines.extend(["", "## Initial calibration", "", f"Initial calibration decisions: {len(initial)}/15.", ""])
    # Curated examples help the judge distinguish negligible edits from improvements.
    anchors = []
    for preference in ("candidate", "other", "tie"):
        options = [row for row in initial if row["preference"] == preference]
        if options:
            anchors.append(max(options, key=lambda row: abs(row.get("strength", 0))))
    for row in anchors:
        path = log.parent / "hitl_queue" / f'{row["pair_id"]}.json'
        if path.is_file():
            pair = json.loads(path.read_text())
            lines.append(f'- Reader chose {row["preference"]} (strength {row.get("strength", 0)}). '
                         f'Candidate: {pair["candidate"][:400]} | Comparison: {pair["comparison"][:400]}')
    _atomic(destination, "\n".join(lines) + "\n")


class ReviewBot:
    def __init__(self, root, chat_id, *, batch_size=4, interval=3600, api=None):
        self.root, self.chat_id, self.api = root, chat_id, api
        self.batch_size, self.interval = batch_size, interval
        self.state_path = root / "telegram_state.json"
        self.log_path = root / "human_feedback.jsonl"
        self.calibration_path = root / "human_calibration.md"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {
            "chat_id": chat_id, "last_sent": 0, "offset": 0, "pairs": {}, "pending": None,
        }
        if self.state["chat_id"] != chat_id:
            raise ValueError("This review state belongs to a different allowed chat")
        self.seen = {row["event_id"] for row in _feedback(self.log_path)}
        if self.seen:
            calibrate(self.log_path, self.calibration_path)

    def save(self):
        _atomic(self.state_path, json.dumps(self.state, ensure_ascii=False, indent=2) + "\n")

    def _record(self, update_id, pair_id, **event):
        if update_id in self.seen:
            return
        pair = self.state["pairs"][pair_id]
        row = {"event_id": update_id, "pair_id": pair_id, "scene_id": pair["scene_id"],
               "timestamp": datetime.now(timezone.utc).isoformat(), "candidate_side": pair["candidate_side"],
               "candidate_id": pair["candidate_id"], "comparison_id": pair["comparison_id"],
               "judge_preference": str(pair.get("judge_preference", "")).casefold(),
               "split": pair.get("split"), "calibration": pair.get("calibration", False),
               "calibration_role": pair.get("calibration_role"), **event}
        history = self.log_path.read_text(encoding="utf-8") if self.log_path.is_file() else ""
        _atomic(self.log_path, history + json.dumps(row, ensure_ascii=False) + "\n")
        self.seen.add(update_id)
        calibrate(self.log_path, self.calibration_path)

    def ingest(self, update):
        callback = update.get("callback_query")
        message = callback.get("message", {}) if callback else update.get("message", {})
        if message.get("chat", {}).get("id") != self.chat_id:
            return None
        if callback:
            kind, _, data = callback.get("data", "").partition(":")
            pair_id, _, vote = data.partition(":")
            pair = self.state["pairs"].get(pair_id)
            if kind != "vote" or vote not in VOTES or not pair or pair.get("message_id") != message.get("message_id"):
                return None
            preference = vote.casefold()
            strength = 0.0
            if vote[0] in ("A", "B"):
                preference = "candidate" if vote[0] == pair["candidate_side"] else "other"
                strength = (1.0 if vote.endswith("+") else .5) * (1 if preference == "candidate" else -1)
            self._record(update["update_id"], pair_id, type="vote", selection=vote, preference=preference, strength=strength)
            return callback["id"]
        if text := message.get("text", "").strip():
            target = message.get("reply_to_message", {}).get("message_id")
            for pair_id, pair in self.state["pairs"].items():
                if target is not None and pair.get("message_id") == target:
                    self._record(update["update_id"], pair_id, type="note", note=text[:4000])
                    break
        return None

    def prepare(self):
        if self.state["pending"] is not None:
            return self.state["pending"]
        now = time.time()
        directory = self.root / "hitl_queue"
        paths = sorted(directory.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name))
        paths = [p for p in paths if p.stem not in self.state["pairs"]]
        verification = [p for p in paths if json.loads(p.read_text()).get("calibration_role") in {"verification", "drift"}]
        initial = verification or [p for p in paths if json.loads(p.read_text()).get("calibration")]
        if initial:
            answered = {r["pair_id"] for r in _feedback(self.log_path) if r["type"] == "vote"}
            pending = [pair for key, pair in self.state["pairs"].items() if key not in answered]
            if any((pair.get("calibration_role") in {"verification", "drift"} if verification
                    else pair.get("calibration")) for pair in pending):
                return None
            paths = initial
        elif now - self.state["last_sent"] < self.interval:
            return None
        if len(paths) < self.batch_size and not initial:
            if len(paths) < 3 or now - paths[0].stat().st_mtime < self.interval:
                return None
        paths = paths[:self.batch_size]
        records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        pair_ids = [path.stem for path in paths]
        public, private = [], {}
        for pair_id, row in zip(pair_ids, records, strict=True):
            if row["id"] != pair_id or not re.fullmatch(r"[a-f0-9]{20}", pair_id):
                raise ValueError(f"Invalid queue ID: {pair_id}")
            side = secrets.choice(("A", "B"))
            public.append(public_pair(row, side))
            private[pair_id] = {
                key: row[key] for key in ("scene_id", "candidate_id", "comparison_id", "judge_preference")
            } | {"candidate_side": side, "message_id": None, "split": row.get("split"),
                 "calibration": row.get("calibration", False), "calibration_role": row.get("calibration_role")}
        document = self.root / "review_batches" / f"{pair_ids[0]}.html"
        _atomic(document, build_html(public))
        self.state["pairs"].update(private)
        self.state["pending"] = {"path": str(document), "pairs": pair_ids, "document_id": None}
        self.save()
        return self.state["pending"]

    async def send_batch(self):
        batch = self.prepare()
        if batch is None:
            return
        if batch["document_id"] is None:
            message = await self.api.call("sendDocument", {"chat_id": self.chat_id,
                                          "caption": "Read the blind scene pairs, then vote below.",
                                          "protect_content": "true"}, document=Path(batch["path"]))
            batch["document_id"] = message["message_id"]
            self.save()
        for pair_id in batch["pairs"]:
            pair = self.state["pairs"][pair_id]
            if pair["message_id"] is not None:
                continue
            buttons = [{"text": vote, "callback_data": f"vote:{pair_id}:{vote}"} for vote in VOTES]
            message = await self.api.call("sendMessage", {
                "chat_id": self.chat_id, "text": f"{pair['scene_id']} · A/B = meaningfully better, A+/B+ = substantially better, Tie = same effect. Reply with a note.",
                "reply_markup": {"inline_keyboard": [buttons]},
                "reply_parameters": {"message_id": batch["document_id"]},
            })
            pair["message_id"] = message["message_id"]
            self.save()
        self.state.update(pending=None, last_sent=time.time())
        self.save()

    async def watch(self):
        while True:
            try:
                await self.send_batch()
            except TelegramError as error:
                print(error, file=sys.stderr, flush=True)
                await asyncio.sleep(error.retry_after)
            else:
                await asyncio.sleep(10)

    async def poll(self):
        while True:
            try:
                updates = await self.api.call("getUpdates", {
                    "offset": self.state["offset"], "timeout": 30,
                    "allowed_updates": ["message", "callback_query"],
                })
                for update in updates:
                    callback_id = self.ingest(update)
                    if callback_id:
                        try:
                            await self.api.call("answerCallbackQuery", {"callback_query_id": callback_id,
                                                                       "text": "Recorded"})
                        except TelegramError as error:
                            print(error, file=sys.stderr, flush=True)
                    self.state["offset"] = update["update_id"] + 1
                    self.save()
            except TelegramError as error:
                print(error, file=sys.stderr, flush=True)
                await asyncio.sleep(error.retry_after)


async def dry_run(root):
    class StandIn:
        async def call(self, method, data, *, document=None):
            if method == "sendDocument":
                assert document.is_file()
            self.number += 1
            return {"message_id": self.number}

        number = 100

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".offline-", dir=root) as temp:
        demo = Path(temp)
        bot = ReviewBot(demo, 42, batch_size=4, interval=0, api=StandIn())
        for i in range(4):
            pair_id = f"{i + 1:020x}"
            draft = _SAMPLE.replace("Nora", ("Nora", "Pia", "Ruth", "Salma")[i])
            row = {"id": pair_id, "scene_id": f"sample-{i + 1}", "candidate_id": "offline-candidate",
                   "comparison_id": "offline-comparison", "judge_preference": "candidate",
                   "candidate": draft,
                   "comparison": draft.replace("drew alongside just as", "arrived when")
                   .replace("clacked against", "struck").replace("halfway down", "on"),
                   "outline": ["A woman brings a missing receipt to the ferry.",
                               "Max copies the number and returns the original.",
                               "She boards the ferry before the ramp goes up."]}
            _atomic(demo / "hitl_queue" / f"{pair_id}.json", json.dumps(row))
        await bot.send_batch()
        pair_id, pair = next(iter(bot.state["pairs"].items()))
        message = {"chat": {"id": 42}, "message_id": pair["message_id"]}
        callback = {"id": "offline-query", "message": message,
                    "data": f"vote:{pair_id}:{pair['candidate_side']}"}
        assert bot.ingest({"update_id": 1, "callback_query": callback}) == "offline-query"
        bot.ingest({"update_id": 2, "message": message | {"text": "Keep actions concrete and dialogue understated.",
                   "reply_to_message": {"message_id": pair["message_id"]}}})
        assert "1/1 comparable" in bot.calibration_path.read_text(encoding="utf-8")
        for src, dst in ((next((demo / "review_batches").glob("*.html")), root / "sample.html"),
                         (bot.log_path, root / "human_feedback.jsonl"),
                         (bot.calibration_path, root / "human_calibration.md")):
            _atomic(dst, src.read_text(encoding="utf-8"))
    print(root / "sample.html")


_SAMPLE = """The ferry drew alongside just as Nora reached the steps. She waited for the deckhand to lower the ramp, then tucked the envelope into her coat. Max watched from the ticket booth. He lifted a hand as though to wave, changed his mind, and came down to meet her.

“Did she sign it?” he asked. His cuffs were wet. He must have gone to fetch the line himself when the boys took their break.

“She did.” Nora kept her hand over the envelope. A gust carried the smell of diesel up from the slip. Somewhere behind the booth, a loose halyard clacked against a pole. “She made me put it in a new envelope. Apparently you keep the old ones.”

“Only if they have something useful written on them.” He glanced at her coat and then back at the ferry. The deckhand had laid the ramp down at an angle and was trying to make it sit flat with the sole of his boot. “What did she put inside?”

At the kitchen table that morning, her aunt had picked through a box of receipts twice. She had put the kettle on between searches and forgotten it until the lid began to rattle. Then she reached into the coat hanging behind her chair and took out the receipt, folded into a square as small as a postage stamp. “The back matters,” she had said, and flattened it with her palm.

Nora opened the envelope. The receipt was so worn at the folds that she held it with both hands. On the back, in her aunt’s narrow handwriting, was a number and the date of the crossing. The ink had bled through to the price on the front. Max took a pencil from behind his ear and wrote the number on a clean ticket.

“Can you read that last digit?” he asked.

Nora leaned nearer. The pencil had left a shine in the groove of the paper. She turned the receipt toward the light and saw the small flat top of a five. “That one gave her trouble too,” she said. “She wrote it over the first time.”

Max checked his copy and put the ticket away. He handed the receipt back without folding it. Halfway down the ramp, a woman with a shopping bag was waiting for them to clear the landing. The deckhand had stopped stamping his foot. He looked toward the wheelhouse, then pointed to the open gate with his chin.

“Come Tuesday if it doesn’t match,” Max said. “I’ll be in the booth until three.”

She slid the receipt into its envelope and ran her thumb along the flap. Her aunt had wanted her to post it. She could see now why the post would have been simpler. Nobody would have asked about the five; nobody would have looked at her coat before deciding what they needed to know. Still, the original was in her hand, and the man had written down the number. It was the first useful thing that had happened all week.

The woman with the shopping bag stepped aside. Nora thanked her and walked onto the deck. She found a seat by the window, set the envelope flat on her thigh, and watched Max lift the end of the ramp. The ferry pulled away gently enough that the water in the gutter hardly moved."""


async def daemon(bot):
    async with asyncio.TaskGroup() as group:
        group.create_task(bot.watch())
        group.create_task(bot.poll())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Generate a sample and test feedback offline")
    parser.add_argument("--runs-dir", type=Path, default=WORKSPACE / "runs")
    args = parser.parse_args(argv)
    if args.dry_run:
        asyncio.run(dry_run((args.runs_dir / "telegram_dry_run").resolve()))
        return
    env = _load_env()
    try:
        chat = int(env.get("TELEGRAM_ALLOWED_CHAT_ID") or "")
        size = int(env.get("TELEGRAM_BATCH_SIZE") or 4)
        minutes = int(env.get("TELEGRAM_MIN_INTERVAL_MINUTES") or 60)
        if not chat or not 3 <= size <= 5 or minutes < 0:
            raise ValueError
    except ValueError:
        parser.error("Set a numeric TELEGRAM_ALLOWED_CHAT_ID, batch size 3–5, and a nonnegative interval")
    try:
        api = Telegram(env.get("TELEGRAM_BOT_TOKEN") or "")
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        with (args.runs_dir / "telegram.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bot = ReviewBot(args.runs_dir, chat, batch_size=size, interval=60 * minutes, api=api)
            print(f"Telegram review bot is watching {bot.root / 'hitl_queue'}", flush=True)
            asyncio.run(daemon(bot))
    except BlockingIOError:
        parser.error("A Telegram reviewer already owns this runs directory")
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
