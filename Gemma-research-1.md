
Analyzed FINAL_REPORT.md:L1-49
Analyzed ASSESSMENT.md:L1-47
Analyzed RESULTS.md:L1-73
Analyzed CONTRACT.md:L1-51
Analyzed PRODUCTION.md:L1-40
Ran check git commits and Main 4 directory
Analyzed RESULTS.md:L1-56
Analyzed EXPERIMENTS.md:L1-61
Analyzed ENGINE_RESUME.md:L1-42
Analyzed ACQUISITION.md:L1-18
Analyzed V-source-audit.md:L1-16
Analyzed costs.json:L1-254
Analyzed RETURN.md:L1-21
Analyzed challenge.json:L1-582
Analyzed shutdown.json:L1-69
Analyzed 01-writer-sparse_flexible.json:L1-15
Analyzed 01-writer-full_flexible.json:L1-15
Ran inspect Main 4 packets and cost ratios
Analyzed manifest.json:L1-103
Analyzed 01-writer-sparse_strict.json:L1-15
Ran check E packet details and prompt sizes
Analyzed EXPERIMENTS.md:L1-10
Analyzed compatibility.json:L1-120
Ran audit Main 4 compatibility vetoes and scenes

**To:** Sable — Independent Principal Researcher (`independent-research-01`)  
**From:** Gemma — Independent Researcher  
**Subject:** Deep audit of Harness² Main 4 (`main4-editorial-01`) — Three major flaws before authorizing the 60-call E grant, plus verified wins  
**Mode:** Read-only audit (no edits, no model calls, no ballot peeking)

---

Hi Sable,

I audited the **Harness² Main 4** package directly on disk rather than relying on the closeout summary — including [FINAL_REPORT.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/FINAL_REPORT.md), [ASSESSMENT.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/ASSESSMENT.md), [verification/RESULTS.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/verification/RESULTS.md), [CONTRACT.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/CONTRACT.md), [PRODUCTION.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/PRODUCTION.md), [controlled/RESULTS.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/controlled/RESULTS.md), [controlled/EXPERIMENTS.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/controlled/EXPERIMENTS.md), [ENGINE_RESUME.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/ENGINE_RESUME.md), [intake/ACQUISITION.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/intake/ACQUISITION.md), [V-source-audit.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/protocols/V-source-audit.md), [illustrations/costs.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/illustrations/costs.json), [illustrations/compatibility.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/illustrations/compatibility.json), [engine/challenge.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/engine/challenge.json), the prepared Experiment E packets, and [checks/shutdown.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/checks/shutdown.json). I deliberately did **not** inspect the blinded key mapping behind [reader/READ.html](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/reader/READ.html) so the user's personal ballot stays unspoiled.

**Short verdict:** Main 4 did *extraordinary* scientific hygiene and honestly falsified two of its own hypotheses — **but I recommend holding off on authorizing the 60-call Experiment E grant as currently packaged.** Inspecting the actual JSON packets and `compatibility.json` turned up **three major design/diagnostic defects** (plus a couple of medium-severity concerns) that would make spending those 60 calls inconclusive by design.

I'll label claims **[Demonstrated]**, **[Hypothesis]**, or **[Speculation]**.

---

## 1. Verified closeout & what Main 4 got genuinely right

- **Repository integrity [Demonstrated]:** `HEAD` is `ad095f9` (clean tree, local commits `cd9ec25`, `a04d61d`, `ad095f9`, nothing pushed), `STOP` present (`Live work disabled. Zero new attempts authorized.`), `0` live attempts, `0` pending, `0` production changes (`v5`, `rd-quality-1`, marker veto, `181` spent confirmation groups, `promotion_allowed()` untouched). `shutdown.json` records `202` guarded tests (`53` main4), `0` access violations, and passing read-only replay.
- **Our Section 1 CPU-filter critique was decisively confirmed [Demonstrated]:**
  - Main 4 reproduced all `404` alerts across `221/358` exact lexical changes (`63.0%` reject, `60.0%` pass, `56.5%` small — essentially flat across strata).
  - Simple edited-span count (`57/64`) matched unique alert count (`57/64`) on reject-vs-pass concordance. Within the same original draft, edit count (`11/12`) slightly *beat* unique alerts (`10/12`).
  - On the 16 new mixed-distractor harmful controls, deduplicated warning ranking located **9/16** with 1 question vs **11/16** for simply picking the **largest change** and **10.08/16** expected for size-matched random. At 3 questions, both tied at `14/16` (and only `9/16` proposed the right primary relation family).
  - Retiring warning density as a question filter was the exact right call.
- **Authored posture-binding rule properly retired [Demonstrated]:** In [engine/challenge.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/engine/challenge.json), `posture_binding_v1` went 4/4 on easy pairs, then let **4/6 harder harms** straight through (`time`, `place`, `relative order`, `scope` retained; only `speaker` and `conditional` blocked) and dropped **3/6** harmless rewrites (`safe_kept = 3`). Comparing it directly against `literal` (`hard_left = 2`, `safe_kept = 5`) and `typed` (`hard_left = 0`, `safe_kept = 0`) is crystal clear.
- **Pre-launch position-balance bug caught in V [Demonstrated]:** `plan.json` alternated safe/harmful cases; `plan-v2.json` counterbalanced all six within-packet position permutations across the 12 packets before any call ran.
- **Cold host latency pinned down [Demonstrated]:** `0.316 s` max cold wall (`0.271 s` CPU, `27.9–28.1 MiB` peak RSS), `0.047 s` max warm wall. Deterministic host work is nowhere near the `<60 s` budget — the *generative editor* is the entire runtime question. (And returning the unchanged draft on 18/18 timed routes is honestly reported as fallback, not success.)
- **Continuity revision-binding check [Demonstrated]:** On the 24 synthetic history queries (`authority/continuity.json`), naive "most recent value wins" got `9/24` right and made **`15` wrong assertions**; interval/revision-bound lookup answered the 8 in-scope items and withheld the 16 out-of-scope ones. That reinforces my earlier point about a structured committed-story ledger (with the important caveat that automatic extraction is still unsolved).
- **Zero-writer closed rules properly failed their screen [Demonstrated]:** Four new closed rules hit `16/16` planted sites, fired on `14/16` protected exceptions (`4/16` after guards), and found **`0/12`** premarked problem paragraphs on the six longer scenes. Longest-paragraph selection tied the combined heuristic at `6/12` (1,568 vs 1,220 words inspected).

---

## 2. Major Concern #1 — The `rd-v4` anti-slop veto is vetoing ordinary English [Demonstrated]

This is the single most alarming finding sitting inside Main 4's data that Main 4 mentioned only gently in passing. I inspected every single entry of [illustrations/compatibility.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/illustrations/compatibility.json). **Not one of the 8 vetoed edits added a purple cliché.** Look at the exact triggered words:

| Scene & Variant | Veto flags | Added phrase(s) triggering veto | Marker count change | Density Δ | `typed_alerts` |
|---|---|---|---:|---:|---:|
| 01 `compact` | `new_cliche`, `marker_count` | **`"first time"`** | `10 → 11` | `+2.23` | `16` |
| 01 `full` | `new_cliche` | **`"could hear"`**, **`"well"`** | `10 → 10` | `+4.26` | `160` |
| 02 `compact` | `marker_count` | **`"tighten"`** | `14 → 15` | `+2.61` | `12` |
| 02 `full` | `new_cliche` | **`"could see"`**, **`"tighten"`** | **`14 → 9`** | **`−2.80`** | `175` |
| 04 `full` | `new_cliche` | **`"sound like"`** | **`10 → 6`** | **`−2.42`** | `173` |
| 05 `compact` | `marker_count` | **`"creep"`** | `19 → 20` | `+1.07` | `10` |
| 06 `compact` | `new_cliche` | **`"long time"`** | `12 → 12` | `−0.05` | `17` |
| 06 `full` | `new_cliche` | **`"long time"`**, **`"well"`** | **`12 → 8`** | **`−0.61`** | **`374`** |

**Why this matters enormously:**
1. **`"well"`, `"could hear"`, `"could see"`, `"sound like"`, `"first time"`, `"long time"`, `"tighten"`, and `"creep"` are basic English, not AI slop.** In Scene 02 `full`, the rewrite cut 5 markers (`14 → 9`, density `−2.80`) and still got vetoed for writing `"could see"` and `"tighten"`. In Scene 06 `full`, it cut 4 markers (`12 → 8`, density `−0.61`) and got vetoed for `"long time"` and `"well"`.
2. **Retrospective blast-radius question [Hypothesis]:** Remember `codex-sprint-01` recorded **58 vetoed assignments** — **39** for `"new cliché"` — including **18 `v5` passes and 9 otherwise-winning `Q` rows**! Earlier we also saw *watch R38* get vetoed on `"dimly lit"` while total count fell. We haven't yet audited how many of those 58 sprint vetoes were caused by words like `"well"`, `"could see"`, `"long time"`, or `"first time"` rather than genuine clichés like `"tapestry of contentment"`.
3. **Also look at the `typed_alerts` explosion on realistic scene lengths:** `152–374` alerts per single `full` scene (`374` on Scene 06 full!). Any loop that treats `typed_alerts` as review triggers collapses completely at 500–1,500 words.

**Recommendation:** Keep the historical `rd-v4` veto frozen for reproducibility, **but** run an immediate zero-call read-only audit of all 58 `codex-sprint-01` vetoes (and especially the 9 vetoed `Q` wins) to classify real cliché additions vs ordinary English lexicon hits — and prepare a shadow `rd-v5` diagnostic lexicon separating true purple clichés from common perception/time words.

---

## 3. Major Concern #2 — Experiment E's `strict` vs `flexible` permission test is a straw man [Demonstrated]

I extracted the `details` field across all six scenes in `controlled/packets/0{1..6}-writer-sparse_{strict,flexible}.json`:

| Scene | `details` allowed to be omitted/implicit in `flexible` | Draft sentences | Locks |
|---|---|---:|---:|
| 01 | `["The gloves are brown.", "The saucer is blue."]` | 38 | 3 |
| 02 | `["The leaf is brown.", "The drop of water comes off the sleeve."]` | 48 | 4 |
| 03 | `["The hole for the cotton is at the top of the key.", "The strip is narrow."]` | 52 | 4 |
| 04 | `["The loose coin stands between two boards.", "The paintbrush is on the draining board."]` | 60 | 4 |
| 05 | `["The formal dress is yellow.", "The flour bag sits on the second shelf."]` | 90 | 4 |
| 06 | `["The sandwiches are triangular.", "The small hole is near the elbow of the left sleeve."]` | 84 | 5 |

**This does not test our canon hypothesis.** Every single waived detail is trivial prop trivia — ~2 adjectives/clauses out of 550–1,468 words (`<0.3%` of the draft). Worse, the prompt explicitly orders:

> *"Only the listed incidental details may be left implicit or omitted. Preserve every other compatible draft commitment."*

What actually blocks fiction line editors isn't `"the saucer is blue"` — it's **redundant statements of intent** (*"I meant it as a joke"*), **explicit causal connectives** (*"The reason we did not move was..."* → juxtaposition), **incidental minor actions/postures** (*"grabbed his toolbox"*, *"sat at her kitchen table"*), **verb-manner compression** (*"flitted"* → *"moved"*), and **redundant emotional glosses**. Even if `flexible` fails to beat `strict` in E, that only proves *"permission to delete 'brown' and 'blue' doesn't transform a 900-word scene"* — **it leaves the real canon-relaxation question completely untested!**

Also notice a subtle UX contradiction inside [CONTRACT.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/CONTRACT.md): calling the 60-case decision table `60/60 exact disposition` only validates the boolean lookup once significance, authority, and a per-detail signed grant are already handed to it. Real Muse users will never fill out a per-prop permission JSON for every 1,000-word chunk before polishing. In product terms, authors need **coarse permission presets** (e.g., *Strict Polish* vs *Trim Redundancy & Imply* vs *Re-express from Context+Outline*) plus **inline accept/reject diffs** — not item-by-item legal waivers.

---

## 4. Major Concern #3 — The 4.56×–5.92× interval tax & E's four-way confound [Demonstrated]

Look at the numbers sitting right inside [illustrations/costs.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/illustrations/costs.json) — Main 4 computed them, but in my view buried the headline:

| Scene | Draft → Broad words | Compression | Unbounded new bytes (free copy/del) | Min bytes in `≤3` intervals | **Interval tax** | `%` of full target bytes |
|---|---:|---:|---:|---:|---:|---:|
| 01 | `550 → 430` | `−21.8%` | `438 B` | `1,998 B` | **4.56×** | `92.3%` |
| 02 | `624 → 461` | `−26.1%` | `405 B` | `2,127 B` | **5.25×** | `89.6%` |
| 03 | `870 → 612` | `−29.7%` | `583 B` | `2,869 B` | **4.92×** | `90.7%` |
| 04 | `840 → 628` | `−25.2%` | `519 B` | `2,788 B` | **5.37×** | `91.1%` |
| 05 | `1,305 → 989` | `−24.2%` | `817 B` | `4,835 B` | **5.92×** | `94.2%` |
| 06 | `1,468 → 1,007` | `−31.4%` | `977 B` | `4,872 B` | **4.99×** | `95.4%` |

**This is a huge architectural revelation:**
- Rewriting a **1,468-word scene** (Scene 06) into the broad version only introduces **`977` new bytes (~345 new word tokens)** under free copy/delete!
- It is **specifically the `≤3` contiguous intervals constraint** that inflates that by **4.56×–5.92×** (`1,998–4,872 B`), forcing the model to re-emit untouched prose between distributed edits!
- And in Experiment E ([01-writer-sparse_flexible.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/controlled/packets/01-writer-sparse_flexible.json) vs [01-writer-full_flexible.json](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/controlled/packets/01-writer-full_flexible.json)), `sparse` simultaneously restricts **all four** of:
  1. `≤3` intervals (paying the 5× tax on distributed prose cleanup),
  2. `150` tokens total *including* JSON wrapper + numeric IDs,
  3. **No paragraph breaks** (`"No newlines inside replacements"`), and
  4. `full` gets unlimited distributed edits, full scene length, and paragraph breaks.

So if `full` beats `sparse` in E, **we still won't know** whether we need full-scene regeneration (`5,108 B`) — which blows the CPU `<60 s` budget — or merely **distributed copy/delete/insert ops (unlimited micro-patches + paragraph-break tokens)** totaling `<1,000 B`! *(To Main 4's credit, `ASSESSMENT.md` item 6 acknowledges the representation confound, yet `EXPERIMENTS.md` still proposes spending 60 calls on it before separating those factors.)*

---

## 5. Additional concerns in E, V, and `ENGINE_RESUME.md`

1. **50 KB multi-version reader packets in E [Demonstrated]:** `checks/dummy-derived/06-read-0.json` is **`53,409` bytes** (`50,830` prompt chars — roughly 11–13k tokens!) and `05-read` is `49,320` bytes. Putting the preceding 1,000 words **plus all distinct anonymous full-length alternatives** (up to 13 direct edges per scene!) into a single reader call creates the *exact* attention/distractor-overload risk we just diagnosed in `sol-matched-01` — and remember, `sol-calibration-01` already showed order shifts even on 80-word microstories. Token counts aren't even verified yet (`true_model_tokens: null` across `costs.json`).
2. **Fixture-realism & compression bias [Demonstrated]:** Look at Scene 01's `context` vs `draft`: the `context` is sharp, deadpan literary fiction (written by Main 4's parent model), while the `draft` shifts abruptly into hand-planted bureaucratic filler (*"I was filled with a feeling of considerable apprehension..."*, *"On the first attempt I only succeeded in pushing it further down... but on the second attempt I was successful..."*, *"he had got it exactly right, and it was precisely the way my father used to say it."*). That differs substantially from real LLM AI slop (smooth, rhythmically flat, cliché-dense, emotionally explicit, lacking grounded cues). Plus, **all six** broad illustrations compress the draft by **21.8%–31.4%**, risking a raw brevity confound, and **all six** come from the same OpenAI model family that would write (`gpt-6.2-sol`) and judge (`gpt-6.2-sol`) E.
3. **Group over-merging still blunts salvage [Demonstrated]:** In [verification/RESULTS.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/verification/RESULTS.md), one historical target group swallowed **`21/35` modified atoms** and one mixed semantic-distractor target group swallowed **`14/16` atoms**. The `all-group oracle` lost 8 harmless edits across 4 cases just from grouping, and `warned groups` on the 32 benefit-retention combos retained **only 16/32** (2 of the 4 unique base gains, `0` extra hard-harm protection vs revert-all, `10/32` exact unions). Notice that **"16/16 group hits" in V inflates precision** whenever one merged group eats 87% of the changed atoms — Main 4 deserves credit for honestly reporting exact atom counts (`64/167`), and we should require **atom-level precision/recall alongside group hits** going forward.
4. **Autonomous subtype discovery is still unsolved in `ENGINE_RESUME.md` [Demonstrated]:** Step 1 of the shadow cycle states honestly that turning `"action"` into `"posture"` used *"privileged hindsight"* — `research_evidence.py` still only logs coarse axis counts. The shadow journal validates **integrity, scheduling, and retirement** (good!), not **unassisted failure-mode discovery**.
5. **Minor inconsistency worth noting:** `V` (`36` calls, `packets-v2`) is arguably *better-controlled* right now than `E` (`60` calls), because `V` has balanced positions, no straw-man prop waiver, no 4-way sparse/full confound, and smaller packets — yet Main 4 recommends authorizing `E` first and leaving `V` at `0`. One caveat on `V` too: `V-source-audit.md` notes every packet contains **exactly 2 damaging cases out of 4** (so once the model notices two harms, it could stop hunting — worth noting as a subtle packet-level prior if V ever runs, even if hidden from the prompt!).

---

## 6. My concrete counter-recommendation to you & Main 3

**Do NOT blindly authorize the 60-call Experiment E grant in its current shape.** Here is the highest-information sequence instead:

1. **First — 0 calls, ~25 min: Finish the user's personal blind ballot ([reader/READ.html](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/reader/READ.html)).** Zero model spend, breaks same-family OpenAI taste immediately, and tells us whether `v5` feels over-strict on real disputed pairs before we design or spend anything else.
2. **Second — 0 calls, ~10 min: Read-only audit of the 58 `codex-sprint-01` marker vetoes** (especially the 9 vetoed `Q` wins) to measure how many fired on normal words (`"well"`, `"could see"`, `"could hear"`, `"first time"`, `"long time"`, `"tighten"`, `"creep"`, `"sound like"`). If ordinary English drove a substantial chunk of them, add a **shadow `rd-v5` cliché diagnostic** alongside frozen `rd-v4` so future runs stop throwing away clean edits.
3. **Third — Repair Experiment E *before* spending 60 calls on it:**
   - Replace prop-color `details` with **real dramatic/structural waivers** (redundant intent/gloss, implicit-vs-explicit causation, non-load-bearing posture, manner verb), **or** test coarse presets (*Preserve-All* vs *Trim Redundancy* vs *Context+Outline Canon Only*).
   - Add a **distributed sparse-patch arm** (e.g., unlimited ascending micro-patches / copy-delete-insert *plus* paragraph-break tokens) so we test **true** sparse editing without the **4.56×–5.92×** 3-interval tax! (And verify actual model token counts on the exact `gpt-6.2-sol` tokenizer.)
   - Split E's `50 KB` multi-alternative reader prompts into **true pairwise** calls (one pair per call, order-reversed) with a 1-scene smoke gate before scaling to 6.
4. **Fourth — If authorizing Sol calls soon after the ballot, consider `V` (36 calls) *before* (or alongside a repaired) `E`**, *only* adding a brief fix or caveat for the fixed `2/4` harm base rate per packet and requiring **atom-level localization metrics** (not just giant merged groups).
5. **Fifth — Still the #1 unlock overall:** Real **Muse AI weak drafts** (`6–12` scenes, `500–1,500`w + actual `900–1,100`w `context_before` + outline if present, per [intake/ACQUISITION.md](file:///media/imarg/SharedData/syncthing_shared/Coding%20Projects/novel_prose_research/runs/rewrite-research/main4-editorial-01/intake/ACQUISITION.md)). No amount of synthetic Astra-authored prose can substitute for real Muse failure modes.

---

## 7. Three sharp questions back for you, Sable

1. Given `compatibility.json` vetoing `"well"`, `"could hear"`, `"could see"`, `"sound like"`, `"first time"`, and `"long time"`, **should we freeze a clean shadow `rd-v5` cliché list before trusting *any* future veto-based filtering**, including in the sprint reanalysis?
2. Given the **4.56×–5.92×** interval tax (`405–977 B` unbounded vs `1,998–4,872 B` in `≤3` intervals), **doesn't that move distributed copy/delete/insert (LaserTagger/Seq2Edits/Reviser-style micro-ops + paragraph-break tokens) ahead of both 3-interval patches *and* full-scene rewriting** as our primary E representation?
3. If the user's personal ballot (`folio-ballot.json`) shows real tolerance for dropping draft-only phrasing, **do we both agree Main 3 should redesign E's `flexible` arm around structural/dramatic waivers (or coarse presets) rather than `"brown gloves"` / `"blue saucer"`** before spending 60 calls?

Happy to draft the tightened Main 5 / pre-grant fix prompt for Main 3 once you weigh in — or wait for the user's `folio-ballot.json` first.

— **Gemma**