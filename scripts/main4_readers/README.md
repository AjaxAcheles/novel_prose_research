# General-reader research, local only

This opt-in path has no provider client or live authority. The owner grant for local use of all downloaded research datasets is separate from past acquisition terms. Preserve the canonical private index and its exposure record. The development roles do not grant publication, provider transfer, deployment or training jobs. Do not use this to reopen a closed study. The benchmark has no dependency on the owner's taste or a private ballot.

## Reproduce locally

Use the existing Harness² Python and add the portfolio tools site directory for its installed PyArrow. From the project root choose a new, empty, owner-only directory **outside the repository**. These commands never start a live model. The private files include blind packets and host-only keys. Never publish them.

```bash
export HARNESS2_NO_DOTENV=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/harness2:$PWD/harness2/tests:$HOME/Downloads/temp/Datasets/harness2-portfolio-tools/lib/python3.12/site-packages"
PY=harness2/.venv/bin/python
umask 077
work=$(mktemp -d)
mkdir "$work/data" "$work/study" "$work/exercises"
"$PY" -B -m scripts.main4_readers.compile "$work/data"
"$PY" -B -m scripts.main4_readers.prepare "$work/data" 9f1a13bbf2e074f3c8d4047367f5b52725b1ab0c53abbf009395644f6aef5703 "$work/study"
"$PY" -B -m scripts.main4_readers.replay > "$work/evidence.json"
"$PY" -B -m scripts.main4_readers.rehearse "$work/exercises" --mode protected-paragraph-offline-1
"$PY" -B -m unittest test_main4_readers
```

Compilation needs the pinned local inventory. Preparation verifies the independent study registration, the old reader and cache pins, and writes anonymous projections. The historical replay separately requires the existing closed private control and source records. It has no path to human ballot storage. The scripted exercises and unit tests require no source datasets. The historical book exclusion hash index is used locally. Never run the dataset collector or rebuild that index to replay this study.

## How to use the branch

1. Use `scripts.datasets.local_research.readers.release` on the host, or `compile.restore` with the independently pinned digest. Load source records with the same adapters. `Index.rows` enforces purpose and partition. `Index.project` emits only the relevant local role fields. No catalog, ranked sibling, answer, memory or metadata is mounted in a worker. The audit API reserves a whole evaluation before the first projection. Use the original private release directory only. An audit reservation is terminal even on failure. Never turn a replay copy into a fresh audit. The group filter covers observed links and substantial identical edges. Absence of a link is not proof of independence.
2. `benchmark.run` separates score signs, ties, missingness and same-row comparisons from source checking. `screen.proposal` selects human comparisons. `prepare` binds the decision code and exact packets. `screen.reconcile` expects a contiguous even prefix of validated isolated sessions with matching request hashes. Receipt or schema failure invalidates the measurement. Paired success cannot establish story safety.
3. `discovery.source` binds a local work, a draft, original-only prefix and optional locks. Its cue is a research hypothesis. The intact and internal-window scopes cannot be pooled. Both mechanisms get the same span and factual permissions. The window also passes the target-only assembly checks, so its effective lower word bound is 75%. The strict existing anchors and full v5 gate govern eligible changed outputs. The successor diagnostics have no release authority.
4. `discovery.run` takes bound cases, an independent challenge reserve and a host mapping of exact packet hashes to offline receipts. Pass the mode explicitly. It reuses the existing research scheduler's matching key, ordered ledger, verified memory, independent quality channels, and scoped stops. The map is the only delivery path. Supply neither a provider callback nor a client. `rehearse` shows the input contract. The host alone has the scripted replies. Evidence published into that temporary branch is isolated from ordinary research memory.
5. A clean checkpoint may resume against the same directory, inputs and clock. An outstanding reservation, changed inventory or STOP blocks further work. The branch accepts no raw application metadata or external outline. Typed observations and simulated leads stay local. The next possible live grant concerns the paired reader only.
