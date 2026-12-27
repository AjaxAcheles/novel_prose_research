# Main 4 offline research tools

These opt-in modules sit beside the Harness² prose engine. Importing them starts no worker. They have no live research dispatch path. The personal reading edition, source material, keys, experimental plans, ledgers and data remain in the ignored local study, `runs/rewrite-research/main4-editorial-01/`. Do not commit or distribute a reading edition.

From the repository root, the self-contained synthetic unit tests need Python 3.12 and NumPy for the patch-cost tests. The integration tests also need Harness² on the Python path. Use the existing project environment.

```bash
export HARNESS2_NO_DOTENV=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/harness2:$PWD/harness2/tests"
harness2/.venv/bin/python -B -m unittest discover -s harness2/tests -p 'test_main4*.py'
```

**Local reconstruction** needs the original frozen, authorized research files and the complete ignored Main 4 directory. A checkout without them will intentionally fail closed. Do not repopulate missing data by opening any other corpus.

```bash
harness2/.venv/bin/python -B -m scripts.main4.replay
```

This entry point disallows writes, model calls, network requests, real ballot returns, protected inputs and subprocesses. It checks the route arguments without consulting any login. It binds the selector and control versions to frozen snapshots, verifies original and corrected traces, reassembles outputs, and checks timing summaries without repeating a benchmark. The personal analyzer is separate. After an explicitly supplied return is in the designated local returns folder use the following command.

```bash
harness2/.venv/bin/python -B -m scripts.main4.ballot --return-file folio-ballot.json
```

## Module map

| Area | Entry points | Limit |
|---|---|---|
| Reading | reader, reader.html, ballot | Local single-reader calibration, no publication or automatic feedback to a model |
| Retrieval and repair | archive, alignment, study, mixed | Never a semantic or story gate |
| Controlled experiments | vignettes, verification, scenes, factorial, forms, rehearsal | Closed projections and fake forms only. A byte budget is a test proxy. No current authorization to run a role |
| Editorial opportunity | operations, opportunity, nomination, finding, editorial | Source-bound alternatives and diagnostic controls |
| Continuity | intake, authority | Metadata and supplied evidence, no automatic provenance or consent |
| Expression and cost | expression, illustrate, compatibility, timing | Fixed target, existing marker diagnostics and CPU-only deterministic work |
| Research memory | engine, mechanism, scope_challenge, discovery | Existing checked lesson and schedule APIs with private in-memory state. Retired hypotheses are local to the shadow experiment |

Never take a mechanical pass as a craft rating. Unknown outcomes, identity, fallback and actual ties are separate. The implementation does not change the existing story contract, reader rubric, quality composite, marker veto or promotion status.
