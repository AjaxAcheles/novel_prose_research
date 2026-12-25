"""Host-only, single-resident WQRM observer. No candidate or ranking interface."""
import atexit
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import select
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
PYTHON = Path("/home/imarg/Downloads/temp/Datasets/harness2-portfolio-tools/bin/python")


def worker():
    from scripts.datasets.build_calibration.wqrm_cpu import load_scorer
    try:
        score, cold = load_scorer()
    except Exception as exc:
        print(json.dumps({"error": "load_" + type(exc).__name__}), flush=True)
        return
    scores = {}
    for line in sys.stdin:
        try:
            started = time.monotonic()
            values = []
            for text in json.loads(line):
                digest = hashlib.sha256(text.encode()).digest()
                if digest not in scores:
                    scores[digest] = score(text)
                values.append(scores[digest])
            reply = dict(values=values, cold_s=cold, inference_s=time.monotonic()-started,
                         peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        except Exception as exc:
            reply = {"error": "inference_" + type(exc).__name__}
        print(json.dumps(reply), flush=True)


def _bounded_request(proc, draft, candidate, deadline):
    def wait(read, write):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not any(select.select(read, write, [], remaining)):
            raise TimeoutError

    # A long scene can exceed pipe capacity before a cold model
    # starts reading. Bound the send as well as the response.
    pending = memoryview((json.dumps([draft, candidate], ensure_ascii=False) + "\n").encode())
    while pending:
        wait([], [proc.stdin])
        pending = pending[os.write(proc.stdin.fileno(), pending[:select.PIPE_BUF]):]
    line = bytearray()
    while not line.endswith(b"\n"):
        wait([proc.stdout], [])
        part = os.read(proc.stdout.fileno(), 4096)
        if not part or len(line) + len(part) > 65536:
            raise ValueError("Invalid observer response")
        line.extend(part)
    return json.loads(line)


class Shadow:
    def __init__(self, python=PYTHON):
        self.python = python
        self.process = None
        self.disabled = None
        self.lock = threading.Lock()

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.communicate()
            self.process = None

    def start(self):
        if not self.python.is_file():
            raise FileNotFoundError
        # The checkpoint is verified on load. Keep credentials and the candidate
        # working directory out of this process, including inherited Python paths.
        env = dict(HOME=str(Path.home()), PATH="/usr/bin:/bin", PYTHONPATH=f"{ROOT}:{ROOT}/harness2",
                   HARNESS2_NO_DOTENV="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        self.process = subprocess.Popen([self.python, "-u", "-m", "scripts.wqrm_shadow"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8")

    def score(self, draft, candidate, *, deadline=None):
        # Optional editor-side ranking shares a single wall budget across
        # alternatives. The independent host evaluation has its own timeout.
        if deadline is None:
            self.lock.acquire()
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.lock.acquire(timeout=remaining):
                return {"status": "unavailable", "reason": "deadline"}
        try:
            if self.disabled:
                return {"status": "unavailable", "reason": self.disabled}
            if not draft.strip() or not candidate.strip():
                return {"status": "unavailable", "reason": "empty_text"}
            started = time.monotonic()
            try:
                if self.process is None:
                    self.start()
                proc = self.process
                if deadline is None:
                    proc.stdin.write(json.dumps([draft, candidate], ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    if not select.select([proc.stdout], [], [], 120)[0]:
                        raise TimeoutError
                    result = json.loads(proc.stdout.readline())
                else:
                    result = _bounded_request(proc, draft, candidate, deadline)
                if "error" in result:
                    self.disabled = result["error"]
                    raise RuntimeError
                a, b = result.pop("values")
                if not all(math.isfinite(v) and 0 <= v <= 10 for v in (a, b)):
                    raise ValueError
                return dict(status="ok", draft_score=a, candidate_score=b, delta=b-a,
                            latency_s=time.monotonic()-started, **result)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                if isinstance(exc, TimeoutError) and deadline is not None:
                    self.close()
                    return {"status": "unavailable", "reason": "deadline"}
                self.disabled = self.disabled or type(exc).__name__
                self.close()
                return {"status": "unavailable", "reason": self.disabled}

        finally:
            self.lock.release()


SHADOW = Shadow()
atexit.register(SHADOW.close)


def observe(row, scene, support=None):
    if "wqrm_shadow" not in row:
        row["wqrm_shadow"] = SHADOW.score(scene["ai_draft"], row["result"].get("rewritten_text") or "")
    if support and "support_wqrm_shadow" not in row:
        row["support_wqrm_shadow"] = SHADOW.score(scene["ai_draft"], support.get("rewritten_text") or "")


if __name__ == "__main__":
    worker()
