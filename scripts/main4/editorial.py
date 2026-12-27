"""Curated interventions for the six controlled development scenes, never writer hints."""

from difflib import SequenceMatcher
from html import escape

from scripts.main4 import scenes
from scripts.main4.alignment import assemble, plan, risks
from scripts.main4.common import encode, freeze, require, sha

# One prechosen deterministic edit per exercise. Selection is assisted.
SIMPLE = {
    "01": (
        "filled with a feeling of considerable apprehension",
        "filled with considerable apprehension",
    ),
    "02": ("She made the decision to remove", "She decided to remove"),
    "03": (
        "It was at this point in the proceedings that we heard",
        "At this point in the proceedings we heard",
    ),
    "04": ("the bottom of each one of them in turn.", "the bottom of each one of them."),
    "05": ("She was well aware of the fact that", "She was well aware that"),
    "06": ("about the question of whether or not", "about whether"),
}
# Written in the parent chat *after* freezing the opportunities. No human outcome.
PATCH = {
    "01": "12-13|The first time I pushed it further down. The second time I got hold of it.\n34|He had it to the life.",
    "02": "3-4|The white line stirred in her hand, then tightened sharply.\n32|Sedge understood him.",
    "03": "14|We heard footsteps coming along the corridor towards the office.\n48-49|In your letter you ask if I still have the key. I do not.",
    "04": "9|Another blue star.\n11|A blue star under every one. All eleven.\n46-47|I sip and pass him the cup. He sips and passes it back.",
    "05": "16|First she noticed the light over the third basket was out.\n59-60|It crept, then gathered speed, stretching into a long thin line.",
    "06": "28|We went on for some time about that fence.\n64-65|For a long time none of us spoke. All we heard was the traffic in the square.",
}
NOTES = {
    "01": (
        "The two short attempts keep the order and the failure. The last line tries the narrator's own idiom.",
        "The idiom could sound regional in a voice that has not quite earned it. The clause about the lining survives only through the immediate context.",
    ),
    "02": (
        "Put the moving line in Sedge’s hand before the signal. Let her understand the gauge without the double negative.",
        "The first change makes knowing into touch. The gauge still warrants air only at this end. Leave the delay before the third pull alone.",
    ),
    "03": (
        "Move the approaching footsteps to the start of the sentence. Let the clerk answer the correspondent in the clerk's own clipped negative.",
        "The shortened form could cost self-importance. Preserve the later defense about who unfolded the strip.",
    ),
    "04": (
        "Count the marks as the two people discover them. Give the two sips one matched pair of beats.",
        "A pause can sound too emphatic. Keep the first individual sips distinct from the exchange that follows. No answer to the request is supplied.",
    ),
    "05": (
        "Keep first and second in order. Let the white patch accelerate by changing the speed of the sentence.",
        "The second frame of noticing is still heavy. The metaphor for slow motion is a choice. Neither flourish proves that the full scene improved.",
    ),
    "06": (
        "Let the club argue in its own collective voice. Make the pause audible before the speaker qualifies her memory.",
        "A short line can shorten the felt silence. The open window is established earlier and becomes implicit here. Keep the hedge, both claims and both tracings.",
    ),
}


def simple(sid, draft):
    a, b = SIMPLE[sid]
    require(draft.count(a) == 1, "Ambiguous simple operation")
    return draft.replace(a, b)


def summary(sid, scene):
    draft = scene["draft"]
    small = simple(sid, draft)
    result, ops = scenes.apply(draft, PATCH[sid])
    targets = {n for n, _ in scene["contract"]["problems"]}
    rows = scenes.units(draft)
    paragraphs = sorted(
        {u.paragraph for u in rows for lo, h, _ in ops if max(lo, u.start) < min(h, u.stop)}
    )
    require(
        set(paragraphs) == targets
        and scenes.locks_ok(scene, result)
        and scenes.locks_ok(scene, small),
        "Protected material or target mismatch",
    )
    scope = plan(draft, result)
    whole = assemble(draft, result, scope, range(len(scope["groups"])))
    require(whole["text"] == result and not whole["bad_seams"], "Bad splice")
    require(not risks(result) - risks(draft), "Surface imbalance")

    def normalize(s):
        return " ".join(s.split())

    def distance(v):
        return 1 - SequenceMatcher(None, normalize(draft), normalize(v), autojunk=False).ratio()

    return {
        "case": sid,
        "words": [len(scene[k].split()) for k in ("prefix", "draft")],
        "draft": sha(draft),
        "simple": sha(small),
        "assisted": sha(result),
        "band": scenes.band(len(draft.split())),
        "targets": paragraphs,
        "wire_bytes": len(encode({"text": PATCH[sid]}).encode()),
        "count": len(ops),
        "literal_locks_intact": True,
        "seams_checked": whole["checked_seams"],
        "new_words": sum(len(s.split()) for _, _, s in ops),
        "delta_words": len(result.split()) - len(draft.split()),
        "normalized_change": [distance(small), distance(result)],
        "semantic_verdict": None,
        "reader_preference": None,
        "model_token_count": None,
        "archived_authority": False,
    }


def render(sources, results):
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>On the page · six development exercises</title>
<style>body{max-width:990px;margin:42px auto;padding:0 4%;color:#22312c;background:#f7f6ee;font:17px/1.6 system-ui}
h1,h2,.prose{font-family:Charter,Georgia,serif}h1{font-size:42px;line-height:1.1}h2{font-size:30px}
a,summary{color:#185e53;cursor:pointer}a{margin-right:1em}article{margin-top:48px;border-top:1px solid #a3a897;padding-top:16px}
.prose{white-space:pre-wrap;font-size:19px;line-height:1.6;background:#fffefb;padding:18px 22px;border-left:3px solid #c28a56}
.row{display:grid;gap:16px;grid-template-columns:1fr 1fr}summary{margin:12px 0}small{color:#556761}
@media(max-width:740px){.row{grid-template-columns:1fr}}</style>
<h1>On the page</h1><p>Six invented development scenes. The writer of the exercises also selected these changes. Read them as proposals. No model experiment, human preference or safety verdict is recorded here.</p>
<p>Each pair shows the altered sentences. The expandable passages preserve the surrounding prose, so you can look for a lost detail or a change of voice. A separate one-site intervention gives a simpler comparison.</p>"""
    ]
    parts.append(" ".join('<a href="#s' + sid + '">' + sid + "</a>" for sid in sources))
    for sid, sc in sources.items():
        d = sc["draft"]
        c = sc["contract"]
        out, ops = scenes.apply(d, PATCH[sid])
        res = results[sid]
        parts.append(
            f'<article id="s{sid}"><small>{sid} · {escape(c["genre"])} · {len(d.split())} words</small><h2>{escape(c["title"])}</h2>'
        )
        parts.append(f"<p>{escape(c['voice'])}</p>")

        def show(title, text):
            parts.append(
                f'<details><summary>{escape(title)}</summary><div class="prose">{escape(text)}</div></details>'
            )

        show("Read the preceding passage", sc["prefix"])
        show("Read the draft", d)
        parts.append("<h3>Two places to try</h3>")
        for lo, h, v in ops:
            parts.append(
                f'<div class="row"><div><small>Draft</small><div class="prose">{escape(d[lo:h])}</div></div><div><small>Proposed</small><div class="prose">{escape(v)}</div></div></div>'
            )
        parts.append(f"<p>{escape(NOTES[sid][0])}</p><p><b>Risk</b> · {escape(NOTES[sid][1])}</p>")
        parts.append(f"<p><b>Protect</b> · {escape(c['exception'])}</p>")
        show("Read the assembled edit", out)
        show("Read just the simpler edit in context", simple(sid, d))
        parts.append(
            f"<small>{res['count']} patches · {res['wire_bytes']} UTF-8 bytes with addresses · {res['new_words']} replacement words · model token count unknown</small></article>"
        )
    return "\n".join(parts) + "\n</html>\n"


def execute(verify=False):
    sources = scenes.sources()
    results = {sid: summary(sid, sc) for sid, sc in sources.items()}
    freeze("controlled/assisted.json", results, verify=verify)
    freeze("controlled/ON_THE_PAGE.html", render(sources, results), verify=verify)
    return results


if __name__ == "__main__":
    for sid, r in execute().items():
        print(sid, r["wire_bytes"], r["new_words"], r["delta_words"], r["normalized_change"])
