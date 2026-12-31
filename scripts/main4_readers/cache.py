"""Replay the archived v3 reader in a disposable interpreter. No provider import or probe."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.datasets.isolation import fingerprint
from scripts.main4.common import require
from scripts.research_split import DATA, ROOT, read_json, sha

ORIGINAL = ROOT / "runs/calibration/v3-replay"
# The released replay tree's isolation module drifted after the original calibration.
# Read only a pinned historical blob, just as research_bias.frozen does.
ISOLATION = "40ef889f2cb2c48ef6e034f5e24fa11bc24ab8b6682bc548b47c86088502ce4d"
REPLAY = """
import sys, json, scripts, sqlite3
from pathlib import Path
from types import SimpleNamespace
def deny(event,args):
    if event.startswith(("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn")):
        raise RuntimeError("Offline only")
sys.addaudithook(deny)
import scripts.datasets.build_calibration as package
here=Path.cwd()
scripts.__path__.insert(0,str(here/"scripts"))
package.__path__.insert(0,str(here/"historical"))
from scripts.datasets.build_calibration import __main__ as frozen, bias_report, offline_report
from scripts.datasets.registry import ROOT, require
saved=json.loads((ROOT/'public_calibration/results.json').read_text())['config']
def version(args, *, text):
    require(args == ['codex', '--version'] and text, 'Unexpected command')
    return saved['cli']
frozen.subprocess=SimpleNamespace(check_output=version)
require(frozen.configuration(package.select(package.load()[0])) == saved, "Historical binding mismatch")
rows,scores=offline_report.recover()
from scripts.datasets.build_calibration import confirm
position=bias_report.rebuild()
same,fresh,config=confirm.plan()
folder=ROOT/"confirmation_v1"
version=confirm.fingerprint(confirm.canonical(config))
limits=json.loads((folder/"thresholds.json").read_text())
pairs={}
with sqlite3.connect(f"file:{folder}/votes.sqlite?mode=ro",uri=True) as db:
    reader=bias_report.Offline(db)
    for role,items in [("controls",same),("fresh",fresh)]:
        expected=json.loads((folder/(role+".json")).read_text())
        for row in items:
            pair=confirm.run_one(row,"pair",reader,version)
            require(pair==expected[row["id"]]["pair"],"Old paired receipt drift")
            pairs[row["id"]]=dict(pair,source=row["source"],role=role,arm="confirmation")
        version=confirm.fingerprint(confirm.canonical([version,limits]))
    costs=dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state"))
smoke=json.loads((ROOT/"public_calibration/results.json").read_text())
for row in package.select(package.load()[0]):
    v=smoke["results"][row["id"]]
    require(row["id"] not in pairs,"Reused group")
    pairs[row["id"]]=dict(scores=v["normalized"],decision=v["decision"],raw=v["raw"],
                          arm="smoke",source=row["source"],role="fresh")
print(json.dumps([rows,scores,position,pairs,costs,smoke["attempts"]]))
"""


def replay():
    require(os.environ.get("HARNESS2_NO_DOTENV") == "1", "Disable dotenv")
    blob = subprocess.check_output(
        ["git", "show", "25f82a8:scripts/candidate_isolation.py"], cwd=ROOT
    )
    require(hashlib.sha256(blob).hexdigest() == ISOLATION, "Isolation pin")
    with tempfile.TemporaryDirectory() as temp:
        for sub in ("historical", "scripts", "runs"):
            shutil.copytree(ORIGINAL / sub, Path(temp) / sub)
        (Path(temp) / "scripts/candidate_isolation.py").write_bytes(blob)
        rows, scores, bias, pairs, costs, smoke = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-c", REPLAY],
                cwd=temp,
                env={
                    "PYTHONPATH": os.pathsep.join((str(ROOT), str(ROOT / "harness2"))),
                    "HARNESS2_NO_DOTENV": "1",
                    "HOME": str(Path.home()),
                    "OPENBLAS_NUM_THREADS": "1",
                },
            )
        )
    require(
        bias == read_json(ROOT / "runs/calibration/position_bias/report.json"), "Position replay"
    )
    require(
        [[scores[fingerprint(x)] for x in row["sides"]] for row in rows if row["source"] == "lamp"]
        == read_json(ORIGINAL / "eval-only/lamp.json"),
        "Archived score drift",
    )
    return (
        rows,
        {k: v["weighted"] for k, v in scores.items()},
        bias,
        pairs,
        dict(confirmation=costs, smoke=smoke),
    )


def reward():
    scores = DATA / "offline_v1/wqrm.json"
    extra = ROOT / "runs/rewrite-research/rd-v1/audit-only/rank-wqrm.json"
    require(
        sha(scores) == "6df217bce28f27869df4da34a36092dab8f75d43658cff676a156ef6ece5533a"
        and sha(extra) == "d733d88f395a3fb84cb569ab26496ea3cf1542eb499d8482f61e93561527038b",
        "Reward cache drift",
    )
    return read_json(scores)["scores"] | read_json(extra)
