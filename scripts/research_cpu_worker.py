"""Mounted alone. Candidate source executes only after limits and syscall isolation."""

import ctypes
import json
import random
import resource
import sys
from pathlib import Path


def isolate():
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (22, 23))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536,) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (96, 96))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    if not ctx.value:
        raise RuntimeError("Missing seccomp")
    for name in (
        b"fork vfork clone clone3 execve execveat socket socketpair ptrace mount umount2 "
        b"unshare setns memfd_create io_uring_setup process_vm_readv process_vm_writev"
    ).split():
        n = lib.seccomp_syscall_resolve_name(name)
        if n < 0 or lib.seccomp_rule_add(ctx, 0x50001, n, 0):
            raise RuntimeError("Isolation unavailable")
    if lib.seccomp_load(ctx):
        raise RuntimeError("Isolation unavailable")


def default(view):
    import re
    import numpy as np
    from collections import Counter

    data = json.loads(Path("/fit.json").read_text())
    edits = [r for r in data if r["source"] == "lamp"]
    pool = sorted(Path("/reference_pool").glob("*.txt"))
    if len(pool) != 26 or not edits:
        raise ValueError("Missing research sources")
    markers = set(json.loads(Path("/markers.json").read_text()))
    words = lambda s: re.findall(r"[^\W_]+", s.casefold())
    # Learn common vs overrepresented diction from fit edits and one equal slice per book.
    novels = [p.read_text() for p in pool]
    blocks = [s[:4500] for s in novels]
    human = Counter(w for text in blocks for w in words(text))
    pre = Counter(w for r in edits for w in words(r["before"]))
    post = Counter(w for r in edits for w in words(r["after"]))

    def flagged(w):
        return (pre[w] + 1) / (sum(pre.values()) + 1) > (human[w] + 1) / (sum(human.values()) + 1) and pre[
            w
        ] >= post[w]

    learned = {w for w in pre if pre[w] >= 3 and pre[w] > post[w] and flagged(w)}
    # Learn whether the reduction of reporting clauses is supported in the fit split.
    reporting = {w for w in ("felt", "noticed", "saw", "realized", "knew", "thought") if pre[w] > post[w]}
    tight = pre["that"] > post["that"]
    rhythm = float(
        np.median(
            [
                len(words(s))
                for text in blocks
                for s in re.findall(r"[^.!?\n]+[.!?]", text)
                if len(words(s)) > 4
            ]
        )
    )

    def features(s):
        seq = words(s)
        n = max(1, len(seq))
        return [
            1,
            len(set(seq)) / n,
            sum(w in markers for w in seq) / n,
            sum(w in learned for w in seq) / n,
            sum(len(w) > 7 for w in seq) / n,
            s.count(",") / n,
            s.count("—") / n,
            sum(w in {"felt", "seemed", "noticed", "saw", "was", "were"} for w in seq) / n,
            n / max(1, len(re.findall("[.!?]", s))) / 30,
        ]

    def sentences(text):
        return [m.group() for m in re.finditer(r"[^.!?\n]+[.!?]", text) if 7 <= len(m.group().split()) <= 60]

    # Ridge classifier of professional vs raw prose. Equal positive and negative examples.
    training = [sentences(r[k]) for k in ("before", "after") for r in edits]
    a, b = [sum(group, []) for group in (training[: len(edits)], training[len(edits) :])]
    n = min(len(a), len(b))
    x = np.array([features(s) for s in a[:n] + b[:n]])
    y = np.array([-1.0] * n + [1.0] * n)
    beta = np.linalg.solve(x.T @ x + 0.1 * np.eye(x.shape[1]), x.T @ y)
    score = lambda s: float(np.asarray(features(s)) @ beta)
    if view["action"] == "rank":
        return sorted(range(len(view["items"])), key=lambda i: (score(view["items"][i]), i))[
            : min(8, (len(view["items"]) + 1) // 2)
        ]

    # Small deterministic candidates; a supplied Python program can replace the complete transform.
    def transform(match):
        s = match.group()
        if any(c in s for c in '"“”') or len(words(s)) < 7:
            return s
        t = re.sub(
            r"\b(in order to|at this point in time|due to the fact that|made an attempt to|"
            r"was able to see)\b",
            lambda m: {
                "in order to": "to",
                "at this point in time": "now",
                "due to the fact that": "because",
                "made an attempt to": "tried to",
                "was able to see": "could see",
            }.get(m[0], m[0]),
            s,
        )
        # Keep modifiers and their strength. Change position rather than silently deleting them.
        options = [t]
        if tight:
            options.append(
                re.sub(
                    r"\b(\w+) that (he|she|they|it|I|we)\b",
                    lambda m: m[1] + " " + m[2] if m[1].lower() in reporting else m[0],
                    t,
                )
            )
        for candidate in tuple(options):
            adverb = re.match(
                r"^(\s*)(He|She|They|We|I) (quietly|gently|slowly|softly) (.+)$", candidate, re.S
            )
            if adverb and adverb[3] in learned:
                subject = adverb[2] if adverb[2] == "I" else adverb[2].lower()
                options.append(adverb[1] + adverb[3].capitalize() + ", " + subject + " " + adverb[4])
            # Split only simple independent subject clauses. Preserve connective force.
            if len(words(candidate)) >= max(18, 1.4 * rhythm) and pre["and"] > post["and"]:
                options.append(
                    re.sub(
                        r", (and|but) (he|she|it|they|I|we) ([a-z]+(?:ed|s)|was|were|had|could|would)\b",
                        lambda m: ". " + m[1].capitalize() + " " + m[2] + " " + m[3],
                        candidate,
                        count=1,
                    )
                )
        changed = list(dict.fromkeys(x for x in options if x != s))
        if not changed:
            return s
        if view["method"] == "classifier":
            return max([s, *changed], key=score)
        return max(changed, key=lambda item: abs(len(item) - len(s)))

    return re.sub(r"[^.!?\n]+[.!?]", transform, view["draft"])


if __name__ == "__main__":
    isolate()
    if sys.argv[1:] == ["--rd-v2"]:
        # An isolated fixed generator. No fit rows, examples or mutable files.
        sys.path.insert(0, "/")
        import polish
        model = json.loads(Path("/model.json").read_text())
        view = json.loads(sys.stdin.buffer.read(300001))
        if view.get("action") == "stress":
            result = {i: options for i, text in enumerate(view["texts"])
                      if (options := polish.propose(text, model))["items"]}
        else:
            result = polish.apply(view, model)
        print(json.dumps(result, allow_nan=False))
        sys.exit(0)

    import numpy as np

    random.seed(173)
    np.random.seed(173)
    args = json.loads(sys.stdin.buffer.read(300001))
    run = default
    if args["source"]:
        env = {"default": default}
        exec(compile(args["source"], "<isolated-candidate>", "exec"), env)
        run = env["transform"]
    print(json.dumps(run(args["view"]), allow_nan=False))
