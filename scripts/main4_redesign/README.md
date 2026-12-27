# Editorial redesign experiments

This is an opt-in research package for the isolated Harness² novel prose adapter. Production editing, scoring, routing, memory and promotion have no dependency on it. There is no model client, grant reader or watch in this package. The frozen local data, results, source snapshots and protocols belong under `runs/rewrite-research/main4-redesign-01/` and stay untracked. A checkout without that data can still run pure unit tests. Data-bound studies must fail closed.

## Entry points

From the project root, with the existing development Python and NumPy, use

```sh
export HARNESS2_NO_DOTENV=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/harness2:$PWD/harness2/tests"
PY=harness2/.venv/bin/python
"$PY" -B -m unittest discover -s harness2/tests -p 'test_redesign*.py'
"$PY" -B -m scripts.main4_redesign.replay
"$PY" -B -m scripts.main4_redesign.cycle --experimental-failure-memory --replay
```

The full replay expects the two local research bundles, the pinned authorized historical inputs, the preserved exclusion index, marker statistics and both independent reviews. It refuses writes, external programs and personal ballot access. There is no supported live mode. The memory exercise without the flag returns immediately. A completed exercise with the flag can only replay. The first study used the existing network-isolated policy worker for deterministic programs. Replay checks its retained sets and outcomes without launching that worker.

## Interfaces and limits

- `common` binds named materials, requires STOP and zero charges and prevents divergent writes. `audit` reproduces old behavior on versioned fixtures. The old code remains available unchanged.
- `codec`, `represent`, `addresses` and `indexed` measure reconstruction, including reversing a complete transaction. `opportunity` ranks paragraphs without target IDs and separately handles assisted authoring slots. `bench` times a fixed preview. An address or hash match alone has no authority to publish prose.
- `materials`, `permissions`, `context`, `length`, `embedding`, `panel` and `viewer` implement invented exercises, policy simulation, a text-free intake preflight and a local browser demonstration. The deliberate controls are ineligible for real qualification.
- `judgment` separates raw reading, localization, evidence support, policy and delivered-text outcomes. `fixtures`, `wire_checks`, `grant` and `dryrun` contain artificial outcomes and accounting tests only. The attestation object binds reviewed information. Identity, trust, meaning and receipt authentication are duties of a separate authorized custodian. No approval or measurement can be created by the parser.
- `verification`, `v_rehearsal` and `closure` distinguish selected atoms from rollback dependencies. `style` is a non-vetoing challenger. `style_controls`, `marker_audit`, `marker_context` and `sensitivity` probe false cues and actual historical decisions without rewriting any records.
- The optional `NovelProseAdapter.editorial_research_hooks` delegates to `host.Boundaries`. `cycle`, `transfer` and `discover` exercise the existing branch proposals, selection, isolated evidence and scheduler. `mutations` and `counterexamples` turn a residual error into a structural test. `boundary_check` confirms that a negative result survives a restart. The input scope is pinned to one invented panel. Retired filters do not become deployment rules.

A subsequent study needs a new version, public controls or documented local rights, current budget and isolation checks, and a fresh directory. Do not remove prior STOP markers or reactivate this package to run a live experiment.
