"""Trusted one-scene entry point inside the candidate's isolated filesystem."""
import contextlib
import json
import sys
import resource

resource.setrlimit(resource.RLIMIT_CPU, (60, 61))
resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))

request = json.loads(sys.stdin.readline())
send_stream = sys.stdout
read_stream = sys.stdin


def send(value):
    print(json.dumps(value, ensure_ascii=False), file=send_stream, flush=True)


class ModelBridge:
    calls = 0

    def complete(self, prompt, *, system=""):
        send({"op": "model", "prompt": prompt, "system": system})
        reply = json.loads(read_stream.readline())
        self.calls = reply["calls"]
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["text"]


sys.path.insert(0, "/packages")
sys.path.insert(0, "/work")
sys.path.insert(0, "/work/sandbox")
with contextlib.redirect_stdout(sys.stderr):
    from sandbox.pipeline import rewrite_scene

    result = rewrite_scene(**request["scene"], llm_client=ModelBridge() if request["budget"] else None)
    text = result["rewritten_text"]
    if not isinstance(text, str):
        raise TypeError("rewritten_text must be a string")
send({"op": "result", "text": text})
