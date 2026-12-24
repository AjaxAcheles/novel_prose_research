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
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        self.process = subprocess.Popen([self.python, "-u", "-m", "scripts.wqrm_shadow"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8")

    def score(self, draft, candidate):
        with self.lock:
            if self.disabled:
                return {"status": "unavailable", "reason": self.disabled}
            if not draft.strip() or not candidate.strip():
                return {"status": "unavailable", "reason": "empty_text"}
            started = time.monotonic()
            try:
                if self.process is None:
                    self.start()
                proc = self.process
                proc.stdin.write(json.dumps([draft, candidate], ensure_ascii=False) + "\n")
                proc.stdin.flush()
                if not select.select([proc.stdout], [], [], 120)[0]:
                    raise TimeoutError
                result = json.loads(proc.stdout.readline())
                if "error" in result:
                    self.disabled = result["error"]
                    raise RuntimeError
                a, b = result.pop("values")
                if not all(math.isfinite(v) and 0 <= v <= 10 for v in (a, b)):
                    raise ValueError
                return dict(status="ok", draft_score=a, candidate_score=b, delta=b-a,
                            latency_s=time.monotonic()-started, **result)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                self.disabled = self.disabled or type(exc).__name__
                self.close()
                return {"status": "unavailable", "reason": self.disabled}


SHADOW = Shadow()
atexit.register(SHADOW.close)


def observe(row, scene, support=None):
    if "wqrm_shadow" not in row:
        row["wqrm_shadow"] = SHADOW.score(scene["ai_draft"], row["result"].get("rewritten_text") or "")
    if support and "support_wqrm_shadow" not in row:
        row["support_wqrm_shadow"] = SHADOW.score(scene["ai_draft"], support.get("rewritten_text") or "")


if __name__ == "__main__":
    worker()
