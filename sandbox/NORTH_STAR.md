# Novel-prose research

Improve the prose of an existing scene while keeping its story intact. Preserve every
plot beat, its order and causality, and the meaning and intent of dialogue. Keep
substantive content. Add sensory detail only when the supplied scene, context, or
metadata supports it. Match the scene's era, viewpoint, and tense.

Production Muse AI should accept a user-configured black-box model, including a
low-cost cloud model or a quantized local model around 27B parameters. Explore
zero-LLM algorithms, fast CPU classifiers with scikit-learn, LightGBM, ONNX or spaCy,
and hybrids. The target laptop has 32 GB RAM and effectively no GPU memory. Ablate
optional metadata and surrounding context to learn what helps and what constrains
the prose unnecessarily.

- A scene has a hard budget of two writer calls. Use verified free NVIDIA or Cline routes for writing experiments and benchmark draft generation where available. These API providers are approved for prose generation and revision only, with retention and training permitted by the user. Keep literary judging on the independent Codex subscription. Paid routes and fallbacks are prohibited. Prefer zero or one when literary quality is comparable. Track costs separately.
- Reserve five opportunities per 20 for passage selection, fidelity checking, alternative ranking, partial recovery and a pretrained CPU editor. Keep three each for routing,
  full scenes, dramatic plans, voice conditioning and alternative selection. Adapt on comparable development evidence.
- The judge must match at least 9 of 12 human decisions in each of two independent batches before automatic promotion.
- Local pipeline CPU time must be under 60 seconds per scene. Model latency is
  tracked separately and carries no R&D penalty.
- Beat fidelity and readable prose take precedence over stylometric targets. Avoid
  detector evasion, purple prose, and anachronistic language. Modern fiction should
  sound modern.
- Preserve distinct author, character and scene voices. Avoid templates that repeatedly
  introduce the same phrases, sentence shapes, stock metaphors or narrative habits
  across unrelated scenes. Reference style is a range of legitimate possibilities.
- Compare corpus-level diversity and voice against the original drafts and surrounding
  narrative context. Severe convergence disqualifies a candidate. Quality, voice,
  diversity, efficiency and different research lineages retain separate dev winners.

Make bold, substantive edits of genuinely weak prose, including sentence and paragraph reconstruction.
Preserve strong prose when further revision would add no value. Quality is a signed improvement
relative to the input; cosmetic differences earn zero. New fidelity errors and style collapse
disqualify a candidate.

## What counts as a literary improvement

Reconstruct a dramatic beat through what this particular narrator notices, avoids,
chooses or misunderstands. Use existing actions, sensory evidence and speech to convey
emotion. Preserve the difference between facts and guesses, between what a character
knows and what the reader knows, and between deliberate distance and flat summary.
Never supply an unsupported motive, action, perception, line of dialogue or fact.

The blind comparison scores immersion (25%), characterization (20%), voice (20%),
specificity (15%), momentum (10%) and rhythm including naturalness (10%). One meaningful,
quoted gain on any of the first four can qualify even on an overall preference tie.
Minor costs in rhythm or momentum may be justified by substantial primary gains. Preserve story, character agency and voice. Grammar fixes alone cannot qualify a literary win.
A single qualifying win on a weak dev scene can preserve an editor as a provisional
specialist for combination and component-removal tests. Whole-pipeline promotion still
requires full dev and held-out evaluation. At mini-dev, require at least 3% change in a valid weak scene for standalone proposals. Stage judging when exactly one weak scene qualifies. Paired support evaluations are exempt. Skipped rows remain unjudged.

Name the defect and the comparison. Test for that defect on a clean reference-pool
passage and a version degraded in the target dimension. Record what the actual
detector, generator or selector did on both. Keep distinct character voices intact.
Measure model-independent routing and validation offline with labeled simulations
when the writer is unavailable. Do not report simulations as model performance.

## Editing weak passages

Generate alternatives before filtering. When a passage explains an emotion twice, summarizes a
dramatic beat, or lurches through a string of identical sentences, try reconstructing the whole
beat. Preserve the viewpoint character's vocabulary, intentional roughness, humor and rhythms.
Use adjacent prose to distinguish a defect from a deliberate choice. Never infer quality from a
book title or the model that drafted it.

Return the result of the shared function in `edit_policy.py`. Pass competing original-offset spans
directly to it. Bind each edit with source_id(ai_draft, start, end) before generation.
For local writers use unique [P1]...[/P1] blocks, a saved ID-to-span mapping,
tagged_blocks(reply, targets) and a final [END_EDITS] marker. Request short outputs
within a dynamic budget sized to the selected region. Whole-scene and multi-paragraph plain responses are allowed. Use only complete unambiguous outputs. Keep safe alternatives
when a model omits a tag. Never align responses by sentence number. Estimate weakness from the source, gain from the specific defect resolved, and
risk from remaining uncertainty. Record alternative origins and which calls generated them. Check actor, action, object, speaker, motivation, viewpoint,
chronology and dialogue in your branch. Flag known story or voice conflicts. Keep risky spans
intact while revising independent passages. Avoid hard word-overlap thresholds, fixed synonym
lists, mandatory token order and per-sentence length caps. Try more than one reconstruction when
the first is unsafe. Never force changes on strong prose.

Review measured generation and rejection counts by tier. Sparse generation calls for broader
operators. High rejection calls for better alternatives and risk calibration. Frequent acceptance
with blind ties calls for better craft diagnosis. A severe loss of voice in a blind comparison
blocks advancement even if other dimensions improve.

Develop on the dev split. Keep the test split for comparing a selected candidate
with the current champion. The editor sees strong controls as ordinary drafts.
Never reveal their identity or supply separate gold excerpts, outlines or judge results.

## Independent deep-research handoff (five reports, December 2026)

These are research leads from five external literature reviews, not validated results or new scoring rules. Use the lead for your own branch to choose a materially different experiment. Verify paper claims, licenses, model downloads, actual installed size and CPU runtime before committing to a technique. Keep all existing evaluation, data isolation, per-family call budgets and diversity requirements. The full reports are retained by the research host.

### Shared lesson: diagnose the whole editing system, not just the score

Past offline candidates scored nearly perfectly on synthetic corruption tasks but altered less than 1% of the actual scenes and mostly achieved ties. Measure separately (1) weak-span detection recall, (2) useful candidate-generation coverage, (3) whether the ranker chooses the best available alternative, and (4) acceptance/rejection rate and reasons. Inspect weak spans for which there is no useful candidate, not just successfully edited spans. Use realistic fluent-but-flat reference-derived alternatives, corruption mechanisms absent from training, book/author-disjoint holdouts, and untouched human-written reference controls. Evaluate meaning-preserving structural changes, clean-control false positives, voice diversity, and genuine literary improvements; never tune to an edit-volume target alone. Avoid benchmarking only reversible corruptions. For claim verification and licensing, start with LAMP (https://arxiv.org/abs/2409.14509), CoEdIT (https://huggingface.co/datasets/grammarly/coedit), IteraTeR, and syntax/discourse literature. Verify corpus permission and benchmark-book exclusion independently. The reports' projected quality gains, timings and package sizes are hypotheses, not observations.

### Algorithmic (zero calls)

Move beyond isolated clause/word changes: generate multiple paragraph-level alternatives using dependency and discourse structure. Trial syntax-directed elimination of genuinely redundant subordinate/expository material while locking predicates, arguments, negation, modality, facts, dialogue and intentional emphasis. Then compare a multi-operator edit lattice (filter-verb unwrapping, nominalization, participial-clause reconstruction, sentence fusion/splitting, redundant discourse pruning) with paragraph-level selection using bounded k-best search or an ILP. Use narrative-mode protection masks for dialogue, free indirect discourse, deliberate repetition and fragments. Add adversarial semantic-invariant tests and report useful candidate coverage separately from accepted edits. A compact UDPipe parser is a candidate; first measure the already available runtime dependencies and actual license/size; self-trained EWT models may avoid licensing restrictions of prebuilt models. Starting sources: Clarke & Lapata, https://doi.org/10.1162/coli_a_00004; Woodsend & Lapata, https://aclanthology.org/D11-1038/; Niklaus et al., https://arxiv.org/abs/2308.00425. Begin with a narrow robust compression/paragraph search pilot, add operators only if fidelity remains intact. Deletion can still introduce new phrase adjacencies: always run the diversity audit.

### Classifier (zero calls)

Challenge the nearly 99% synthetic accuracy by replacing trivial lexical corruption pairs with unseen degradation families and fluent-but-flat hard negatives, including licensed real human revisions where usable. Train a delexicalized feature-rich ranker (dependency, discourse, rhythm, information structure, context-conditioned features) over a broader structural edit lattice; compare a simple linear ranker with LightGBM/LambdaMART ranking, and coordinate selected edits across the scene using dynamic programming. Group robustness and risk-calibrated abstention are optional ablations, not an assumed cure. Quantify generation recall before fitting more rankers, ranking regret on hard negatives, and false reverts on untouched prose. A small learned tag/point/infill editor (FELIX/EdiT5) and bidirectional entailment screen are alternatives if resource limits permit, but entailment/lexical similarity must not replace real factual and craft evaluation. Sources: https://arxiv.org/abs/2003.10687, https://arxiv.org/abs/2205.12209, https://arxiv.org/abs/1911.08731. Check that reference book/team splits are feasible with the actual 26-book pool; do not assume the report's larger corpus counts are available.

### Local-model (zero metered Ollama calls)

Explore a truly generative compact edit model rather than another trigram phrase ranker: (1) Flan-T5-small paragraph reconstruction with explicitly locked entity/quote placeholders, bounded decoding and offline selection; (2) FELIX/EdiT5-style keep/delete/reorder plus limited contextual infilling; (3) only if feasible, a compact causal model producing grammar-constrained cursor/span edit operations (SmolLM2-135M vocabulary pruning proposed). Keep a deterministic fallback. First prove a CPU-only inference spike, output correctness and actual full workspace footprint before undertaking fine-tuning. Stripped llama.cpp or ONNX C runtime may fit, but encoder-decoder architecture support, GGUF conversion/quantization, pretrained weights, licensing and runtime estimates must be verified; use already-mounted scientific packages when available. Do not assume training on this laptop is feasible or that a model's advertised weight size equals its deployed footprint. Sources: https://huggingface.co/google/flan-t5-small, https://arxiv.org/abs/2205.12209, https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct, https://github.com/ggml-org/llama.cpp.

### Hybrid (at most one call)

Prefer the lowest-dependency proposed variant first: trained multi-sentence craft-defect/span router, usable offline fallback, one Ollama request with plain paragraph-ID sentinel blocks and immutable fact anchors; locally validate edits and splice valid complete blocks into the original. Compare the same trained offline components with and without the single call; measure span targeting accuracy and rejection causes. Accept independently valid paragraphs rather than reverting the entire scene for one invalid patch. Test adversarial true paraphrases and genuine contradictions to calibrate asymmetric checks; consider small NLI only after deterministic invariants are working. The larger dual-ONNX scorer/NLI stack is a later experiment, not a requirement. Sentinel syntax/termination and partial parsing reliability must be measured across all three writers. Sources: https://arxiv.org/abs/2409.14509, https://doi.org/10.1162/tacl_a_00453, https://doi.org/10.18653/v1/2024.emnlp-industry.91. The current bridge can retain complete, uniquely tagged blocks on truncation.

### Prompt/context (one call preferred, two maximum)

Test a one-call paragraph-indexed anchored rewrite with compressed context: compare direct short boundary bridges versus a compact register/voice card inferred from local context (Biber-style features), versus both, versus raw context. Facts/quotes/numbers/negation and viewpoint are immutable where present in the source; preserve paragraph order and reconstruct unchanged regions locally. Measure metadata fields separately with leave-one-out or fractional-factorial ablation rather than bundling all fields; compare equal actual model/token budgets on reference-only scenes with all three local writers. A second call is justified only for unresolved faulty blocks and only if its quality gain warrants lost efficiency bonus. Consider whole-scene generation plus safe aligned splicing as a competing architecture. The current bridge limits tagged responses to 512 tokens and accepts only complete blocks on truncation. Sources: https://arxiv.org/abs/2505.00679, https://doi.org/10.18653/v1/2024.emnlp-industry.91, https://doi.org/10.1162/tacl_a_00638.

### Current benchmark and required experiments

Challenge-v2 now includes six exact, published human-written controls (four dev, two held-out), restoring the intended split composition: dev 10 poor / 6 mediocre / 4 strong; held-out 4 poor / 2 mediocre / 2 strong. Strong control input is its original published prose. The benchmark control texts remain hidden from the proposer; independent reference-pool excerpts substitute for its strong example checks. Preserve intentional high-quality prose without gratuitous edits. The first two parallel rounds have concrete branch-specific report experiments with required measured evidence; pursue these before returning to unguided exploration.
