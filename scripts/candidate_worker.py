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

    def complete(self, prompt, *, system="", response_format=None, target_words=None, source_span=None,
                 temperature=None):
        if revision and (system or response_format != "plain" or temperature != .9
                         or list(source_span or []) != [0, draft_length]):
            raise ValueError("Unsupported revision request")
        request = {"op": "model", "prompt": prompt, "system": system}
        if temperature is not None:
            request["temperature"] = temperature
        if response_format is not None:
            request["response_format"] = response_format
        if target_words is not None:
            request["target_words"] = target_words
        if source_span is not None:
            request["source_span"] = list(source_span)
        send(request)
        reply = json.loads(read_stream.readline())
        self.calls = reply["calls"]
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["text"]


revision = request.get("revision", False)
draft_length = len(request["scene"]["ai_draft"])
if revision:
    if set(request["scene"]) - {"ai_draft", "context_before", "outline"}:
        raise ValueError("Forbidden revision input")
    request["scene"]["revision_mode"] = True

sys.path.insert(0, "/packages")
sys.path.insert(0, "/work/sandbox/artifacts/vendor")
sys.path.insert(0, "/work")
sys.path.insert(0, "/work/sandbox")
with contextlib.redirect_stdout(sys.stderr):
    from sandbox.pipeline import rewrite_scene

    result = rewrite_scene(**request["scene"], llm_client=ModelBridge() if request["budget"] else None)
    text = result["rewritten_text"]
    if not isinstance(text, str):
        raise TypeError("rewritten_text must be a string")
send({"op": "result", "text": text, "edit_stats": result.get("edit_stats"),
      "applied": result.get("applied"), "alternatives": result.get("alternatives")})
