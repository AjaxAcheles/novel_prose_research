# Novel prose baseline

This checkpoint records the companion source files used by the Novel Prose
adapter. Active files live in the parent research workspace. To restore a
checkpoint, copy the contents of its three source directories to the
corresponding directories in that workspace. Preserve the live
`sandbox/EXPERIMENTS.tsv` if it contains run history.

The reference corpus, frozen benchmark scene data, runtime credentials, and
generated reviews live in the research workspace.

## Code evolution

The runner uses Bubblewrap on Linux. The Codex proposer edits candidate Python
with a writable candidate mount and read-only mounts for manifest-approved
reference-pool books. Candidate execution runs without a network or corpus
mounts. A parent-owned bridge meters model calls. Each Codex judge vote runs in a
fresh empty workspace. The trusted runner supplies blind text and reader calibration. Install CPU libraries such as scikit-learn in the existing
Harness2 virtual environment to expose them read-only to candidate sandboxes.

A bounded smoke run uses a separate checkpoint namespace and scores one
algorithmic proposal on six stratified development scenes.

```bash
source "harness2/.venv/bin/activate"
harness2 --bench novel_prose --substrate cx --mode sequential --workers 1 --rounds 1 --mini-dev-only
```

Full rounds screen six scenes per candidate. If a majority are unchanged or
near-identical, the runner records a no-op before invoking the judge. Only the
strongest qualifying branch advances to full dev. A failed scene contributes −0.25 to the ranked
mean. A parent needs at least 85% dev passes, and promotion needs at least 95%
plus a held-out win. Keep the live research logs when restoring these source
files.
