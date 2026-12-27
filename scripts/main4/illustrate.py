"""Render controlled editorial alternatives in an offline comparison, with explicit caveats."""

import json
from html import escape

from scripts.main4 import editorial, expression, scenes
from scripts.main4.common import RUN, freeze, offline, require, sha
from scripts.research_cases import local

NOTES = {
    "01": (
        "Let the narrator price even her own bad nerves. Give the button a line of its own before the two possible names arrive.",
        "The button keeps the green thread and the two initials. “Halfway through a fold” places a pause more precisely than the draft. “He had my father exactly” could broaden a vocal imitation into a likeness.",
        "Keep the exactness tied to the word alone. Try “He had the madam exactly.”",
    ),
    "02": (
        "Make the reader wait between the second and third pulls. The answer about the gauge should sound like a man limiting his liability.",
        "The reason for holding the brake remains conditional. “One pull” follows the tightening. It may sound like an additional movement. The final sound must remain uncertain.",
        "Try joining the tightening to the first pull and listen again for an unintended fourth signal.",
    ),
    "03": (
        "Use the clerk’s inventory voice to make the marrow an official receipt. Let the final denial occupy its own paragraph.",
        "The date, possession, author of the note and contents of the inventory have different evidential status. “On his return from dinner” is less clear about who is returning than the original.",
        "Name the porter in that clause. Restore the distinction between the official register and the clerk’s direct self-defense if the shorter answer feels too dramatic.",
    ),
    "04": (
        "Give the odd cup more work to do. Keep the two separate sips, the space between the people and the request that receives no answer.",
        "“Comes and goes” can turn an uneven stream into an intermittent one. “Half the morning” is intended as an impression, but the draft supplies no time of day at the tap. Neither point is licensed just because other details are incidental.",
        "Keep the original uneven stream. Try “It takes an age to fill the kettle.” Avoid adding a time of day.",
    ),
    "05": (
        "Let the reader follow the white flour, encounter the unexpected screw and wait for a second order before the final action begins.",
        "The basket in the earlier passage is steel. Its identity with the third basket is not explicitly proven. The new reference to steel may overreach. The order changes, the screw’s origin stays unknown and the pull remains incomplete.",
        "Use “the basket” at the second mention. The material buys little and carries a provenance risk.",
    ),
    "06": (
        "Make the vote about the fence sound like a score. Let the reader trace the apparent number twice with Dot, without naming it.",
        "The pause before “I think you did” still matters. The new list of votes can make a remembered argument feel like an actual ballot. No one proves who wore the jersey.",
        "Keep the separate totals but introduce them as recollections if the scene begins to sound like minutes of a meeting.",
    ),
}


def render(verify=False):
    offline()
    raw = local(RUN, "illustrations/costs.json").read_bytes()
    costs = json.loads(raw)
    sources = scenes.sources()
    other = expression.proofs()
    out = [
        """<!doctype html><html lang="en"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Four ways through a scene · Muse</title>
<style>
:root{--bg:#f3f0e7;--paper:#fffefa;--ink:#222e29;--accent:#1c534c;--line:#d4d7c9;--note:#5a655d;--tint:#e1ebe3;--serif:Charter,"Iowan Old Style",Georgia,serif}
*{box-sizing:border-box}body{max-width:1420px;margin:auto;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui;padding:32px 3% 90px}
h1,h2{font:normal clamp(31px,4vw,48px)/1.1 var(--serif);margin:8px 0 16px}h2{font-size:32px}
h3{font-size:14px;color:var(--accent);text-transform:uppercase;letter-spacing:.08em;margin:0 0 20px}
.kicker,small{color:var(--note);font-size:14px}.kicker{font-size:12px;text-transform:uppercase;letter-spacing:.18em;font-weight:700}
.intro{max-width:84ch}.head,.actions,nav{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
a{color:var(--accent)}nav{margin:26px 0;justify-content:flex-start;gap:6px}
nav a,select,button{border:1px solid var(--line);border-radius:6px;color:var(--ink);text-decoration:none;padding:9px 13px;background:var(--paper);font:inherit}
nav a:hover,nav a[aria-current="page"]{color:white;background:var(--accent)}details{border-top:1px solid var(--line);padding:11px 0}
summary{color:var(--accent);cursor:pointer;font-weight:600}details p{max-width:86ch}
.actions{border:solid var(--line);border-width:1px 0;padding:13px 0;position:sticky;top:0;background:var(--bg);z-index:1}
.page{background:var(--paper);border:1px solid var(--line);padding:clamp(18px,3vw,42px);margin:14px 0;border-radius:10px}
.prose{font:19px/1.62 var(--serif);white-space:pre-wrap;overflow-wrap:anywhere}
.prefix,.single{max-width:78ch;margin:18px auto}.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}
.warning{border-left:4px solid #ae643e;padding:5px 14px;background:var(--paper);max-width:90ch}
[hidden]{display:none!important}@media(max-width:840px){.grid{grid-template-columns:1fr}.actions{position:static}.prose{font-size:17px}.actions label{display:block;width:100%}select{max-width:100%}body{padding-top:18px}}
</style>
<div class="head"><div class="kicker">Muse · Controlled exercises</div><a href="../controlled/ON_THE_PAGE.html">See only the small edits ↗</a></div>
<h1>Four ways through a scene</h1>
<p class="intro">Read the preceding passage, then compare the draft, one simple change, a few targeted changes or a full editorial pass. These original exercises and edits were written for this investigation. They are separate from the blind study. No independent reader has endorsed these examples.</p>
<noscript>Enable local JavaScript to switch comparisons. All versions are shown below.</noscript><nav>"""
    ]
    for sid, sc in sources.items():
        out.append(f'<a href="#s{sid}">{sid} · {escape(sc["contract"]["title"])}</a>')
    out.append("</nav>")
    for sid, sc in sources.items():
        c = sc["contract"]
        d = sc["draft"]
        b = other[sid]
        r = costs[sid]["broad"]
        require(sha(b) == r["assisted_text_sha"], "Unbound broad exercise")
        a = editorial.simple(sid, d)
        z = scenes.apply(d, editorial.PATCH[sid])[0]
        out.append(
            f'<section id="s{sid}"><div class="kicker">{escape(c["genre"])} · {r["draft_words"]:,} draft words</div>'
        )
        out.append(
            f'<h2>{escape(c["title"])}</h2><details><summary>Preceding passage · {len(sc["prefix"].split()):,} words</summary><div class="page prose prefix">{escape(sc["prefix"])}</div></details>'
        )
        goal, risk, cut = NOTES[sid]
        out.append(
            f'<details><summary>After reading · Editorial notes and open questions</summary><p><strong>Intended effect</strong> · {escape(goal)}</p><p>{escape(c["voice"])}</p><p class="warning">{escape(risk)}</p><p>{escape(cut)}</p><p><strong>What the machine can check</strong> · All specified literal locks and all {r["dialogue"]} direct quotations survive in order. The broad version requires at least {r["min_new_bytes_by_intervals"][-1]:,} replacement bytes in three intervals with free addresses. Semantic fidelity and reader preference remain open.</p></details>'
        )
        labels = ["Draft", "Single change", "Compact edit", "Full illustration"]
        out.append('<div class="actions">')
        for side, j in [("Left", 0), ("Right", 3)]:
            out.append(f'<label>{side} <select data-role="{side}">')
            if side == "Left":
                out.append('<option value="-1">Hide this column</option>')
            for k, name in enumerate(labels):
                out.append(
                    f'<option value="{k}"' + (" selected" if j == k else "") + f">{name}</option>"
                )
            out.append("</select></label>")
        out.append(
            '<button type="button">Swap sides</button></div><div class="panes grid"></div><div class="originals">'
        )
        for label, t in zip(labels, [d, a, z, b], strict=True):
            out.append(
                f'<article class="page"><h3>{label} · {len(t.split()):,} words</h3><div class="prose">{escape(t)}</div></article>'
            )
        out.append("</div></section>")
    out.append("""<script>
const sections=[...document.querySelectorAll("section")];
for(const s of sections){
 const originals=s.querySelector(".originals"),pages=originals.children,holder=s.querySelector(".panes"),[l,r]=s.querySelectorAll("select");
 function show(){
  const single=l.value==="-1"||l.value===r.value;
  holder.className="panes "+(single?"single":"grid");
  holder.replaceChildren(...(single?[r]:[l,r]).map(x=>pages[Number(x.value)].cloneNode(true)));
 }
 l.onchange=r.onchange=show;s.querySelector("button").onclick=()=>{if(l.value!=="-1"){const v=r.value;r.value=l.value;l.value=v;show()}};
 originals.hidden=true;show();
}
function change(){
 const chosen=sections.find(s=>"#"+s.id===location.hash)||sections[0];
 for(const s of sections)s.hidden=s!==chosen;
 for(const link of document.querySelectorAll("nav a")){if(link.hash==="#"+chosen.id)link.setAttribute("aria-current","page");else link.removeAttribute("aria-current")}
}
window.addEventListener("hashchange",()=>{change();window.scrollTo(0,0)});change();
</script></html>""")
    freeze("illustrations/READ_THE_SCENES.html", "\n".join(out), verify=verify)


if __name__ == "__main__":
    render()
