"""Render already-blinded pairs as a single, offline HTML page."""
from __future__ import annotations

from html import escape


def _prose(text: str) -> str:
    return "".join(f"<p>{escape(p.strip())}</p>" for p in text.split("\n\n") if p.strip())


def build_html(pairs: list[dict]) -> str:
    if not 3 <= len(pairs) <= 5:
        raise ValueError("Review batches must contain 3–5 pairs")
    scenes = []
    for i, pair in enumerate(pairs, 1):
        scene = escape(pair["scene_id"])
        # Only allowlisted public fields enter this file. All source text is escaped.
        outline = "".join(f"<li>{escape(beat)}</li>" for beat in pair.get("outline", []))
        before = _prose(pair.get("context_before", ""))
        after = _prose(pair.get("context_after", ""))
        drawer = (
            f"<details><summary>Context / Outline</summary><h3>Before</h3>{before}"
            f"<h3>Outline</h3><ol>{outline}</ol><h3>After</h3>{after}</details>"
        ) if (outline or before or after) else ""
        panels = [
            f'<article class="side-{side.lower()}"><h3>{side}</h3>{_prose(pair[side])}</article>'
            for side in ("A", "B")
        ]
        scenes.append(f'''
<section aria-labelledby="scene-{i}">
  <h2 id="scene-{i}">{scene}</h2>
  <fieldset>
    <legend class="sr">Reading view for {scene}</legend>
    <input type="radio" id="a-{i}" class="a" name="view-{i}" checked>
    <label for="a-{i}">A</label>
    <input type="radio" id="b-{i}" class="b" name="view-{i}">
    <label for="b-{i}">B</label>
    <input type="radio" id="both-{i}" class="both" name="view-{i}">
    <label for="both-{i}">Both</label>
    <div class="panels">{''.join(panels)}</div>
  </fieldset>
  {drawer}
</section>''')
    return _START + "\n".join(scenes) + _END


_START = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Scene review</title>
<style>
:root {color-scheme:light dark; --paper:#fbf7ef; --ink:#29231f; --muted:#6e5e53;
  --panel:#fffdf7; --edge:#dfd2c1; --accent:#7b3326; --active:#f2e4d7}
@media (prefers-color-scheme: dark) { :root:not([data-theme=light]) {--paper:#1c1a19;
  --ink:#efdfce; --muted:#c4b4a6; --panel:#272321; --edge:#55443b; --accent:#f5b19f; --active:#49332b}}
:root[data-theme=dark] {color-scheme:dark; --paper:#1c1a19; --ink:#efdfce; --muted:#c4b4a6;
  --panel:#272321; --edge:#55443b; --accent:#f5b19f; --active:#49332b}
:root[data-theme=light] {color-scheme:light}
* {box-sizing:border-box}
body {margin:0; background:var(--paper); color:var(--ink); font:16px system-ui,sans-serif}
main {margin:auto; max-width:75rem; padding:1rem clamp(1rem,4vw,3rem) 3rem}
header {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.7rem;
  margin-bottom:2rem; padding-bottom:1rem; border-bottom:1px solid var(--edge)}
h1 {font:600 clamp(2rem,6vw,3.5rem) Georgia,serif; margin:0; letter-spacing:-0.03em}
h2 {font-size:1rem; color:var(--muted); font-weight:600; margin:0 0 .85rem; overflow-wrap:anywhere}
h3 {font:600 .85rem system-ui,sans-serif; color:var(--accent); margin:0 0 .9rem}
section + section {margin-top:2.5rem}
fieldset {margin:0; padding:0; border:0; min-inline-size:0}
.sr,fieldset input {position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%)}
label,button {display:inline-block; margin:0 .3rem .7rem 0; border:1px solid var(--edge);
  padding:.65rem .9rem; border-radius:.35rem; font:600 .9rem system-ui; background:var(--panel);
  color:var(--ink); cursor:pointer; min-height:2.6rem}
header button {margin:0}
input:checked + label {background:var(--active); border-color:var(--accent); color:var(--accent)}
input:focus-visible + label,button:focus-visible,summary:focus-visible {outline:2px solid var(--accent); outline-offset:2px}
.panels {display:grid; gap:.8rem}
article {background:var(--panel); border:1px solid var(--edge); padding:clamp(.9rem,3vw,2.25rem);
  border-radius:.4rem; min-width:0}
p,li {font:clamp(1.05rem,1.6vw,1.17rem)/1.72 Georgia,serif; overflow-wrap:break-word}
p {max-width:67ch; white-space:pre-line; margin:0 0 1em}
p:last-child {margin-bottom:0}
.a:checked ~ .panels .side-b,.b:checked ~ .panels .side-a {display:none}
.both:checked ~ .panels {grid-template-columns:repeat(2,minmax(0,1fr))}
details {color:var(--muted); margin-top:.6rem; border-bottom:1px solid var(--edge); padding:0 0 .8rem}
summary {cursor:pointer; padding:.45rem 0}
details h3 {margin-top:1rem}
@media (max-width:38rem) {.both:checked ~ .panels {grid-template-columns:1fr}}
</style></head>
<body><main>
<header><h1>Scene review</h1><button id="theme" type="button" hidden>Switch theme</button></header>
'''

_END = '''
</main><script>
const root = document.documentElement;
const toggle = document.querySelector("#theme");
const defaultDark = matchMedia("(prefers-color-scheme: dark)").matches;
try { const saved = localStorage.getItem("prose-theme"); if (saved) root.dataset.theme = saved; } catch {}
toggle.hidden = false;
toggle.addEventListener("click", () => {
  const current = root.dataset.theme || (defaultDark ? "dark" : "light");
  root.dataset.theme = current === "dark" ? "light" : "dark";
  try { localStorage.setItem("prose-theme", root.dataset.theme); } catch {}
});
</script></body></html>
'''
