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

- A scene has a hard budget of three LLM calls. Zero or one earns an efficiency bonus.
- Local pipeline CPU time must be under 60 seconds per scene. Model latency is
  tracked separately and carries no R&D penalty.
- Beat fidelity and readable prose take precedence over stylometric targets. Avoid
  detector evasion, purple prose, and anachronistic language. Modern fiction should
  sound modern.

Develop on the dev split. Keep the test split for comparing a selected candidate
with the current champion. Never give a rewrite pipeline the human excerpt, target
outline, or human-vs-model result as an input.
