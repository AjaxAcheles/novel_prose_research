# Controlled rewrite pilot

The current free NVIDIA trial terms permit use of submitted text to improve AI models. Cline's privacy notice also defers upstream training policies to its providers. The user subsequently authorized provider training and retention for story-writing requests. Free pricing and writing-only purpose checks continue to apply.

- [NVIDIA API Trial Terms, sections 2 and 3](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf)
- [Cline privacy notice](https://cline.bot/privacy)

Use a private directory outside the synced workspace. Run the offline manifest check with the configured Harness2 Python:

```bash
harness2/.venv/bin/python -m scripts.controlled_rewrite_pilot --private /tmp/harness2-controlled-private
```

Add `--generate` to execute eligible assignments. Verify Ollama is serving on loopback with cloud access disabled. The pilot checks installed model digests against the original manifest. The provider interface reads credentials only from the configured host environment. Never put keys in the route manifest or candidate files.

The external route manifest is specified by `NOVEL_PROSE_VERIFIED_ROUTES`. An individual model route requires the exact endpoint, upstream, model ID and revision, verification and expiry timestamps, terms and retention evidence, explicit zero-cost verification and either no-training/retention verification or the user's documented acceptance, purpose allowlist, credential environment variable and approved payload hashes. This manifest is evidence-dependent. There is no verified example to activate by default.

The regular executor also checks matched pilot activation evidence and source-span scope. It reconstructs external requests on the host. External-only jobs are currently restricted to development data. Changing the route changes the evaluation identity. Use a new, separately identified local run to roll back.

Use `--codex-fallback` for independent literary judging through the existing subscription. NVIDIA and Cline are restricted to story generation and revision, including prompt experiments and benchmark draft generation. The prior-pair checks remain diagnostic and official promotion still requires existing verification.

Generation checkpoints marked pending may represent a request that reached the provider. Preserve those checkpoints and reconcile them before retrying. A resumed completed response is reused. Pilot outputs and diagnostic judgments must stay in the private directory. Public aggregate reports live under runs/reconstruction-pilots.

## Initial dry run and local execution

The dry run reproduced all 36 frozen assignments with their original scene hashes. No external manuscript requests were made. The twelve external assignments were blocked by missing route clearance. Three local requests were initiated on the original 8B checkpoint. One returned a truncated response, one ended with a provider error with uncertain completion, and the third was interrupted after the comparison was suspended. Their checkpoints remain in the private directory. The other 21 assignments were left unjudged because the external comparison could not proceed. No writer replacement was authorized.

The public report is under `runs/reconstruction-pilots/controlled-f8140968e85aee64/REPORT.md`. External API judging is disabled under the updated writer-only policy. Optional NLP package staging has no verified package catalog installed yet. The pretrained editor and the support proposals will require measured experiments in a subsequent research cycle.

## External pilot update

The user expressly permitted data retention and training by NVIDIA and Cline for writing tasks. The provider rejects judge and non-writing purposes, and accepts only explicitly free pinned routes. The authenticated Cline catalog listed fixed `:free` model IDs. The completed external pilot used `cline/z-ai/glm-5.3:free` with low reasoning effort for the resumed assignments. The benchmark-generation adapter supports a permissioned external writing route for new provisional drafts. Existing frozen benchmarks were unchanged.

See `runs/reconstruction-pilots/EXTERNAL_WRITER_REPORT.md` for provider feasibility, results and limitations.
