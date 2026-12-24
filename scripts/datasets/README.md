# Portfolio intake · Phase 0

Run from the project root. The host store is
`~/Downloads/temp/Datasets/harness2-portfolio`, an owner-only directory
on a separate volume. Verify it stays outside sync and candidate mounts.
Do not put signed links, source text or reviewer decisions into the Git lock.

```bash
PY=harness2/.venv/bin/python
"$PY" -m scripts.datasets.ingest inventory --all --dry-run
"$PY" -m scripts.datasets.ingest inspect --dataset lamp
# Fetch the three legacy assets after sealing the expanded intake
"$PY" -m scripts.datasets.ingest stage --all --execute
# All commands below are offline
"$PY" -m scripts.datasets.ingest normalize --all --execute
"$PY" -m scripts.datasets.ingest audit-overlap --all
"$PY" -m scripts.datasets.ingest verify --all --verify-only
```

The offline build rechecks every acquisition lock and normalizes four inputs.
The official LAMP test has 215 professional-edit proxy pairs. Keep it separate
from the 1,206 order-specific WritingRewards rows and the two WPB files.
The three legacy records in `assets` are supplemented by the official split
under `portfolio_acquisition`. Other sources have no research grants.
Use the tools environment only for intake. The TMAS reader is pinned by
revision and README digest and runs with isolated imports in private staging.

For updates, inspect publisher metadata first. Check rights, revision, object
IDs and exact bytes. Review a bounded private copy and its schema. Compare
Git blob IDs against the publisher tree and store the independent SHA-256,
counts and field types in manifest.json. Review registry and lock together.
The acquisition command refuses to learn a new hash over the network.

Use only the release ID printed by a successful verification. Each release
has a host-only SQLite index, evaluation and quarantine JSONL and COMPLETE.json.
The lookup offsets are bytes. Raw records remain under raw/source/revision.
The SQLite index and normalized files are disposable derivatives of locked
inputs. Rebuild in an empty private store with the same code, interpreter,
SQLite version and corpus. Keep failed and older releases isolated. Never
edit a frozen directory or use the latest directory by modification time.
Verify-only uses temporary space to independently rebuild and compare all
files. It never publishes. A crash may leave unreferenced private staging
files. Account for these in disk checks and inspect before cleanup.

Use isolation.audit_view on the host for metadata only. The local account
can read the files directly, so filesystem isolation from research workers
is mandatory. No fitting, prompts, writer or judge exports are enabled.
The overlap audit checks all exact eight-word matches against local books and
benchmark fields. It quarantines connected groups with three shared distinct
eight-grams per comparison, at least half containment or exact text equality.
This is a conservative review queue. Unknown authors, short paraphrases and
rights to transmit require separate clearance. Do not interpret the eligible
audit count as the number of human-labeled professional edits.

## Expanded portfolio acquisition

The owner authorized downloads for this research. Preserve the publisher's
license text as evidence and record that authorization separately. The cache
limits are 5 GiB per file, 15 GiB overall and a 30 GiB free-space floor.
PyArrow, the Hugging Face client and the CPU model runtime live in the
sibling `harness2-portfolio-tools` environment.

Run `python -m scripts.datasets.acquire_portfolio` with the tools environment.
Optional positional source names select specific entries. Interrupted assets
use Range where the server supports it, then verify the full file. Inspect
`acquisition.json` and `acquisition.sqlite` for per-file results. Run
`python -m scripts.datasets.inspect_portfolio` to verify bytes and write
provenance, then `python -m scripts.datasets.seal` for the book and file checks
and `python -m scripts.datasets.portfolio_report` for the
file-by-file report and manifest update. Use `portfolio_report --progress`
while transfers are active. WQRM has a separate offline CPU smoke check
via `python -m scripts.datasets.check_wqrm`.

Staging under `intake/` provides no training or remote loader privileges.
Study-specific split checks and overlap review are required before export.
An upstream HTTP failure, partial asset or failed schema check remains
visible in the acquisition ledger.
