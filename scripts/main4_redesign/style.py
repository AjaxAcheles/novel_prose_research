"""Prospective shadow-only figurative phrase diagnostic. No reward or veto."""

import re
from collections import Counter

# No references to individual manuscript keys, identities or scores.
AFFECT = r"(?:grief|sorrow|fear|shame|anguish|sadness|joy|emotion(?:s)?|regret|uncertainty|love|hope|doubt|anger|anxiety|pain|despair|contentment|happiness|memories|feelings|excitement|loss|confusion|guilt|dread|relief)"
TEMPLATES = {
    "fabric": rf"\b(?:tapestry|fabric|patchwork|mosaic|kaleidoscope|quilt) of (?:[a-z]+ )?{AFFECT}\b",
    "water": rf"\b(?:wave|waves|tidal wave|sea|ocean|flood|tide|torrent|deluge) of (?:[a-z]+ )?{AFFECT}\b",
    "weather": rf"\b(?:storm|whirlwind|maelstrom|tempest|hurricane) of (?:[a-z]+ )?{AFFECT}\b",
    "music": rf"\b(?:symphony|chorus|orchestra|cacophony|melody) of (?:[a-z]+ )?{AFFECT}\b",
    "weight": rf"\b(?:weight|burden) of (?:the |his |her |their )?{AFFECT} (?:bore|pressed|settled|weighed|crushed)",
    "silence": r"\b(?:deafening silence|silence (?:was|became|grew) deafening|silence (?:hung|lay) heavy|silence thick enough to cut)\b",
    "frozen_time": r"\b(?:time|the world) (?:seemed to |appeared to )?(?:stand|stood) still\b",
    "breath": r"\b(?:breath|air) (?:that )?(?:\w+ ){1,4}(?:know|known|realize|realized|noticed) (?:\w+ ){0,4}holding\b",
    "spine": r"\b(?:chill|shiver|tingle) (?:\w+ ){0,4}(?:down|up) (?:\w+ ){0,2}spine\b",
    "heart": r"\bheart (?:hammered|pounded|thundered|beat) (?:like (?:a |an )?(?:drum|jackhammer)|in (?:\w+ )?chest)\b",
    "ice": r"\b(?:blood (?:ran|turned) (?:ice )?cold|blood froze in (?:\w+ )?veins)\b",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in TEMPLATES.items()}
LITERAL = re.compile(
    r"\b(?:canvas|museum|exhibit|pattern book|quilted|loom|thread|embroid\w*|sheet music|title|score|painting|weave|named|titled|sign|placard|diagnosis|cardiogram|stethoscope|metronome|pendulum|clockwork|stopwatch|performance|lyrics?|stop button|stage cue|slogan|advertisement)\b",
    re.I,
)
VOICE = re.compile(
    r"\b(?:mock\w*|mimic\w*|ironi\w*|parody|recit\w*|refrain|joke|quotation|clich[eé]|satir\w*|catchphrase|deliberate\w*|word for word)\b",
    re.I,
)
SPEECH = re.compile(r'[“"”]')


def in_speech(s, pos):
    head = s[:pos]
    return head.count("“") > head.count("”") or head.count('"') % 2 == 1


def window(s, start, end):
    left = max([0] + [m.end() for m in re.finditer(r"[.!?\n]", s[:start])])
    right = re.search(r"[.!?\n]", s[end:])
    return s[left : end + (right.start() if right else len(s))]


def surface(text):
    return sorted((m.start(), m.end(), k) for k, rx in PATTERNS.items() for m in rx.finditer(text))


def inspect(source, target, context=""):
    budget = Counter(k for _, _, k in surface(source))
    events = []
    for a, b, k in surface(target):
        local = window(target, a, b)
        if budget[k]:
            budget[k] -= 1
            status = "prior_family"
        elif in_speech(target, a):
            status = "dialogue"
        elif LITERAL.search(local) or VOICE.search(local) or VOICE.search(context[-450:]):
            status = "context_exception"
        else:
            status = "stock_candidate"
        events.append({"old_or_new": status, "family": k, "offset": [a, b]})
    return {
        "high": any(e["old_or_new"] == "stock_candidate" for e in events),
        "observations": events,
        "automatic_veto": False,
        "safe": None,
    }
