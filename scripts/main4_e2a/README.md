# E2a · Closed study and W1 authoring instruments

The E2a research grant is **closed**. This package records a failed first delivery. There is no retry, resumption right or outstanding balance. Keep the original STOP, code and receipt chain. Do not use the historic transport for another experiment. Ordinary Harness² entry points do not load this package.

From the repository root, using the existing project environment, run the offline checks with

```bash
export HARNESS2_NO_DOTENV=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/harness2:$PWD/harness2/tests"
PY=harness2/.venv/bin/python
"$PY" -B -m scripts.main4_e2a.replay
"$PY" -B -m unittest discover -s harness2/tests -p 'test_e2a*.py'
```

Replay expects the preserved, untracked local evidence in `runs/rewrite-research/main4-e2a-live-01/`, earlier controlled bundles, the registered exclusion index and the frozen study inputs. It refuses network, process creation and writes. The tests use temporary fixtures only, and data-bound tests skip when the local package is absent.

## Scope of the modules

- `common` reconstructs the precise previously approved registry. `book`, `live`, `route`, `transport` and `measure` are frozen evidence of the historical implementation. Hashes bind them to the closed study. Keep these immutable. No provider power is conferred by a checkout of the code.
- `report` independently reconciles the terminal receipt, frozen scoring logic and complete denominator. `viewer` renders the comparison and recorded evidence locally. No submitted user judgments are opened.
- `startup_study` is a historical, unauthenticated and networkless local startup diagnostic with no model turn. `notice` challenges a prospective warning-telemetry repair in memory. The original warning category was stored without its message. The cause cannot be recovered.
- `engine` is off by default. The opt-in shadow verifies receipt-linked transport evidence through existing procedural and scheduling APIs, then tests a competing next research choice when memory is withheld. It cannot publish to working research memory or qualify an editor.
- `writing` and `writing_outcome` prepare the four-setting W1 nomination contrast. They have no live sending method. Their exact eight writer packets are unapproved. Local source checks require external factual review, and local pair views require actual willing readers. There are no opinions in the preparatory outputs.

For a newly approved study, use a distinct campaign and a reviewed new transport. Preserve phase, safe diagnostic categories and digests on interruption. Never interpret missing evidence as an editorial failure, a tie, an author preference or a reusable release policy.
