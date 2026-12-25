"""Behavior tests using temporary research trees and an ephemeral HTTP listener."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time

import pytest

from dashboard.collector import (
    COLUMNS, Collector, feedback_votes, parse_experiments, parse_processes, quota_wait, redact,
)
from dashboard.network import LOOPBACK, select_hosts, zerotier_addresses
from dashboard.server import DashboardServer, json_bytes, log_delta

PAIR = "0123456789abcdef0123"
RUN = "cx-fixture"
ROUND = "round-000001"
BRANCH = "prompt-1"
ARTIFACT = f"runs/novel_prose/{RUN}/{ROUND}"
TOKEN = "123456789:" + "AbC_-0123456789" * 3


def write(root, relative, contents):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")
    return path


def record(gate="passed", composite="0.85"):
    return "\t".join(("2026-12-13T00:30:30+00:00", f"{RUN}/{ROUND}/{BRANCH}", "parallel",
                      "dev", "dev/binnie-nevada__01", gate, "1", ".8", ".7", ".6",
                      composite, "2", "15", "keep-on-dev"))


def test_experiments_skip_truncated_and_malformed_records():
    first = record()
    content = "\t".join(COLUMNS) + "\n" + first + "\nmissing\tcolumns\n" + record("noop", "") + "\n" + first
    rows = parse_experiments(content)
    assert len(rows) == 2
    assert (rows[0]["composite"], rows[0]["llm_calls"]) == (0.85, 2)
    assert rows[1]["composite"] is None
    assert parse_experiments("scene_id\tgate\n") == []
    assert parse_experiments("\t".join(COLUMNS) + "\n" + record(composite="NaN") + "\n")[0]["composite"] is None


def test_scene_matrix_includes_unscored_test_scenes(tmp_path):
    write(tmp_path, "sandbox/EXPERIMENTS.tsv", "\t".join(COLUMNS) + "\n" + record() + "\n")
    write(tmp_path, f"{ARTIFACT}/snapshot.json", json.dumps({"test": ["test/author-sample-book__07"]}))
    result = Collector(tmp_path).experiments()
    assert result["matrix"]["dev/binnie-nevada__01"][f"{RUN}/{ROUND}/{BRANCH}"]["composite"] == 0.85
    assert result["scenes"][-1] == {"id": "test/author-sample-book__07", "book": "Sample Book", "split": "test"}


def test_round_moves_from_partial_to_completed_and_caches(tmp_path):
    write(tmp_path, f"{ARTIFACT}/snapshot.json", '{"mode":"parallel","dev":[]}')
    write(tmp_path, f"{ARTIFACT}/{BRANCH}/proposal.json", '{"family":"prompt","hypothesis":"Improve rhythm"}')
    write(tmp_path, f"{ARTIFACT}/mini-dev.json", '{"prompt-1":{"stage":"mini-dev","composite":0.8}}')
    path = write(tmp_path, f"{ARTIFACT}/summary.json", '{"mode":"parallel","dev":')
    collector = Collector(tmp_path)
    assert collector._round(Path(ARTIFACT))["complete"] is False
    path.write_text(json.dumps({"mode": "parallel", "dev": {BRANCH: {"stage": "full-dev", "composite": .9}},
                                "selected": BRANCH, "held_out": {"composite": .87}, "promoted": True}))
    round_ = collector._rounds()[0]
    assert round_["complete"] and round_["held_out"]["composite"] == .87
    candidate = round_["candidates"][0]
    assert candidate["hypothesis"] == "Improve rhythm" and candidate["outcome"] == "promoted"
    assert candidate["mini_dev"]["composite"] == .8
    assert collector._completed_round(Path(ARTIFACT), collector._json(Path(ARTIFACT) / "summary.json")) is round_


def test_legacy_summary_maps_by_recipe(tmp_path):
    recipe = {"name": "Use structure", "family": "classifier", "weights": {"long": 2}}
    write(tmp_path, f"{ARTIFACT}/recipes/classifier-1.json", json.dumps(recipe))
    write(tmp_path, f"{ARTIFACT}/summary.json", json.dumps({
        "mode": "parallel", "dev": [{"recipe": recipe, "composite": .7, "passed": 10}], "selected": "classifier-1"
    }))
    row = Collector(tmp_path).rounds()["rounds"][0]["candidates"][0]
    assert row["branch"] == "classifier-1" and row["composite"] == .7
    assert row["outcome"] == "selected parent" and row["stage"] == "full-dev"


def test_quota_countdown_uses_timestamp_and_stops_on_progress():
    start = datetime.fromisoformat("2026-12-13T00:00:00+00:00").timestamp()
    retry = "[2026-12-13T00:00:00+00:00] Subscription quota reached. Retrying in 12974s."
    wait = quota_wait([retry], start + 60, now=start + 74)
    assert wait["eta"] == start + 12974 and wait["remaining"] == 12900 and not wait["estimated"]
    assert quota_wait([retry, "Stage 2 prompt-1"], start, now=start + 60) is None
    assert quota_wait(["Retrying in 3s"], start, now=start + 4)["remaining"] == 0
    assert quota_wait(["Retrying in 8 seconds."], start, now=start + 3)["estimated"]


def test_zerotier_parser_and_strict_host_selection():
    addresses = ("2: eth0 inet 10.2.0.1/24 scope global eth0\n"
                 "3: ztfirst inet 192.168.192.121/24 scope global ztfirst\n"
                 "4: ztdown inet 192.168.5.6/24 scope global ztdown\n"
                 "5: ztsecond inet 10.4.1.1/24 scope global ztsecond\n"
                 "6: ztinvalid inet 0.0.0.0/24 scope global ztinvalid\n")
    links = ("3: ztfirst: <BROADCAST,UP,LOWER_UP> mtu 2800\n4: ztdown: <BROADCAST> mtu 2800\n"
             "5: ztsecond: <BROADCAST,UP> mtu 2800\n6: ztinvalid: <UP> mtu 2800")
    found = zerotier_addresses(addresses, links)
    assert found == [("ztfirst", "192.168.192.121"), ("ztsecond", "10.4.1.1")]
    assert select_hosts(found) == [LOOPBACK, "192.168.192.121"]
    assert select_hosts(found, "10.4.1.1") == [LOOPBACK, "10.4.1.1"]
    assert select_hosts([]) == [LOOPBACK]
    for forbidden in ("0.0.0.0", "10.2.0.1", "127.0.0.1"):
        with pytest.raises(ValueError):
            select_hosts(found, forbidden)


def test_secret_redaction_preserves_valid_json():
    raw = 'TELEGRAM_BOT_TOKEN="' + TOKEN + '"\nAuthorization: Bearer hidden-value\nAPI_KEY="another-value"'
    cleaned = redact(raw)
    for secret in (TOKEN, "hidden-value", "another-value"):
        assert secret not in cleaned
    assert json.loads(json_bytes({"log": raw})) == {"log": cleaned}


def test_feedback_votes_require_complete_and_valid_vote():
    good = {"type": "vote", "pair_id": PAIR, "selection": "A", "candidate_side": "A",
            "preference": "candidate", "judge_preference": "candidate"}
    bad = good | {"selection": "B"}
    assert feedback_votes(json.dumps(good)) == {}
    mixed = json.dumps(good) + "\n{malformed\n" + json.dumps(bad) + "\n"
    assert feedback_votes(mixed) == {PAIR: good}


@pytest.fixture
def workspace(tmp_path):
    write(tmp_path, f"runs/hitl_queue/{PAIR}.json", json.dumps({
        "id": PAIR, "candidate_id": BRANCH, "comparison_id": "human_gold", "candidate": "private candidate text",
        "comparison": "private gold text", "candidate_side": "B"
    }))
    write(tmp_path, "runs/logs/prose-harness.log",
          f"Novel prose round 1 (parallel), 20 dev scenes\nUnrecognized normal diagnostic {BRANCH}\n"
          f"Secret callback {TOKEN}\nPartial line")
    write(tmp_path, "runs/logs/prose-bot.log",
          f"Telegram bot watching queue\nPair {PAIR}: {BRANCH} vs human_gold\nBatch {PAIR} dispatched\n"
          f"Pair {PAIR}\n  B: human_gold\nNetwork error: retrying\n")
    write(tmp_path, "sandbox/RESEARCH_LOG.md", f"## Ordinary research\n\n{BRANCH} beat human_gold.\n")
    write(tmp_path, f"{ARTIFACT}/{BRANCH}/pipeline.diff", "--- old\n+++ new\n@@ -1 +1 @@\n-old\n+new\n")
    write(tmp_path, f"{ARTIFACT}/{BRANCH}/proposal.json", '{"family":"prompt"}')
    return tmp_path


def test_unvoted_mapping_suppressed_while_normal_research_remains(workspace):
    collector = Collector(workspace)
    hitl = collector.hitl()
    assert hitl["pending_pairs"] == 1 and hitl["votes"] == 0 and hitl["agreement_pct"] is None
    assert not any(value in json.dumps(hitl) for value in (PAIR, BRANCH, "human_gold", "private"))
    bot, _ = collector.log_lines("bot")
    assert any("watching" in line for line in bot)
    assert any("dispatched" in line for line in bot)
    assert any("Network error" in line for line in bot)
    assert not any(BRANCH in line or "human_gold" in line for line in bot)
    harness, _ = collector.log_lines("harness")
    assert any("Unrecognized normal diagnostic" in line for line in harness)
    assert not any(TOKEN in line or "Partial line" in line for line in harness)
    assert f"{BRANCH} beat human_gold." in collector.research()["research_log"]
    assert "+new" in collector.diff(RUN, ROUND, BRANCH)
    vote = {"pair_id": PAIR, "type": "vote", "selection": "A", "candidate_side": "A",
            "preference": "candidate", "judge_preference": "candidate"}
    write(workspace, "runs/human_feedback.jsonl", json.dumps(vote) + "\n")
    assert collector.hitl()["agreement_pct"] == 100 and collector.hitl()["pending_pairs"] == 0


@pytest.fixture
def http(workspace):
    stop = threading.Event()
    server = DashboardServer((LOOPBACK, 0), Collector(workspace), {"local": LOOPBACK}, stop)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        stop.set()
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def http_response(port, path, method="GET", headers=None):
    connection = HTTPConnection(LOOPBACK, port, timeout=3)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read(), response.headers
    finally:
        connection.close()


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "OPTIONS", "TRACE", "PATCH", "MKCOL"])
def test_http_rejects_non_read_methods(http, method):
    status, _, headers = http_response(http, "/api/overview", method)
    assert status == 405 and headers["Allow"] == "GET, HEAD"


def test_head_and_host_validation(http):
    status, body, headers = http_response(http, "/api/rounds", "HEAD")
    assert status == 200 and not body and int(headers["Content-Length"]) > 0
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert http_response(http, "/api/rounds", headers={"Host": "elsewhere.invalid"})[0] == 400


@pytest.mark.parametrize("target", [
    "/.env", "/benchmark_data/gold.txt", "/runs/hitl_queue/" + PAIR + ".json",
    "/api/rounds/../round-000001/prompt-1/diff",
    "/api/rounds/%2e%2e/round-000001/prompt-1/diff",
    "/api/rounds/%252e%252e/round-000001/prompt-1/diff",
    "/api/rounds/cx-fixture/round-000001/prompt-1%2f..%2f..%2f.env/diff",
    "/api/rounds/cx-fixture/round-000001/prompt-1%5c..%5csecret/diff",
])
def test_http_blocks_direct_and_traversal_requests(http, target):
    assert http_response(http, target)[0] == 404


def test_diff_blocks_symlinks_inside_and_outside_workspace(workspace, http):
    diff = workspace / ARTIFACT / BRANCH / "pipeline.diff"
    for target in (workspace / "sandbox/RESEARCH_LOG.md", Path("/etc/hostname")):
        diff.unlink()
        diff.symlink_to(target)
        assert http_response(http, f"/api/rounds/{RUN}/{ROUND}/{BRANCH}/diff")[0] == 404
    sandbox = workspace / "sandbox"
    sandbox.rename(workspace / "other")
    sandbox.symlink_to(workspace / "other")
    assert json.loads(http_response(http, "/api/research")[1])["research_log"] == ""


def test_log_stream_has_safe_initial_snapshot_and_delta(workspace, http):
    connection = HTTPConnection(LOOPBACK, http, timeout=5)
    connection.request("GET", "/api/stream/logs?source=bot&tail=50")
    response = connection.getresponse()
    try:
        assert response.status == 200
        first = response.readline()
        lines = json.loads(first.removeprefix(b"data: "))["lines"]
        assert "Network error: retrying" in lines
        assert BRANCH not in first.decode() and "human_gold" not in first.decode()
        assert response.readline() == b"\n"
        with (workspace / "runs/logs/prose-bot.log").open("a") as log:
            log.write("Ordinary new status\n")
        update = response.readline()
        if update.startswith(b":"):
            response.readline()
            update = response.readline()
        assert json.loads(update.removeprefix(b"data: ")) == {"append": ["Ordinary new status"]}
    finally:
        connection.close()


def test_log_delta_resets_for_rotation_and_appends_for_sliding_window():
    assert log_delta(["a", "b"], ["b", "c"]) == {"append": ["c"]}
    assert log_delta(["a", "b"], ["other"]) == {"lines": ["other"]}
    assert log_delta(["a", "b"], ["a", "b"]) is None


def test_concurrent_reads_tolerate_replacement(workspace):
    collector = Collector(workspace)
    dest = workspace / ARTIFACT / BRANCH / "pipeline.diff"
    scratch = dest.with_suffix(".tmp")
    def replace():
        for _ in range(15):
            scratch.write_text("+replacement\n")
            scratch.replace(dest)
            time.sleep(.003)
    with ThreadPoolExecutor(3) as pool:
        writer = pool.submit(replace)
        checks = list(pool.map(lambda _: collector.diff(RUN, ROUND, BRANCH), range(30)))
        writer.result()
    assert all(item is None or item.endswith(("+new\n", "+replacement\n")) for item in checks)


def test_parse_processes_extracts_sanitized_roles_and_elapsed():
    sample = (
        "128298 730 Wed Dec 23 18:24:00 2026 harness2/.venv/bin/python -m scripts.phase3_gate --workers 1 --launch\n"
        "129387 600 Wed Dec 23 18:26:00 2026 /opt/codex exec --model gpt-6.2-sol /work/round-000001/cycle-0001-proposal-01/sandbox_candidate\n"
        "31479 54000 Wed Dec 23 03:27:00 2026 /usr/local/bin/ollama serve\n"
        "99999 10 Wed Dec 23 18:35:00 2026 /usr/bin/bash -c echo SECRET_TOKEN\n"
    )
    items = parse_processes(sample)
    assert [i["role"] for i in items] == ["phase3_gate", "codex", "ollama"]
    assert items[0]["elapsed_seconds"] == 730 and "workers=1" in items[0]["detail"]
    assert "cycle-0001-proposal-01" in items[1]["detail"] and "gpt-6.2-sol" in items[1]["detail"]
    assert "SECRET_TOKEN" not in json.dumps(items)


def test_phase3_activity_and_experience_summary(tmp_path):
    write(tmp_path, "runs/novel_prose/cx-p3test/PHASE3_ACCEPTANCE.json", json.dumps({
        "run": "cx-p3test", "model": "nvidia/test", "temperature": 0.9, "status": "parallel",
        "completed": 0, "workers": 1, "live_exit_gate_passed": False,
    }))
    write(tmp_path, "runs/novel_prose/cx-p3test/round-000001/snapshot.json", "{}")
    write(tmp_path, "runs/novel_prose/cx-p3test/round-000001/judge_audit/secret.json", "{}")
    write(tmp_path, "runs/novel_prose/experience.jsonl", '{"id":"1"}\n{"id":"2"}\n\n')
    write(tmp_path, "runs/novel_prose/EXPERIENCE.md", "# Experience\n\nLesson one.\n")
    (tmp_path / "runs/novel_prose/cx-p3test/link.json").symlink_to("/etc/hostname")
    collector = Collector(tmp_path)
    p3 = collector._phase3()
    assert p3["run"] == "cx-p3test" and p3["temperature"] == 0.9 and p3["status"] == "parallel"
    activity = collector._recent_activity("cx-p3test")
    paths = [item["path"] for item in activity]
    assert "PHASE3_ACCEPTANCE.json" in paths
    assert "round-000001/snapshot.json" in paths
    assert not any("judge_audit" in p or "link.json" in p for p in paths)
    res = collector.research()
    assert res["experience_records"] == 2
    assert "Lesson one." in res["experience_md"]


def test_experimental_story_rubric_and_private_evidence(tmp_path):
    version = "story-independent-x2-v5"
    write(tmp_path, f"{ARTIFACT}/summary.json", json.dumps({"dev": {BRANCH: {"stage": "mini-dev"}}}))
    write(tmp_path, f"{ARTIFACT}/{BRANCH}/evaluations/dev/weak.json", json.dumps({
        "judge": {"gate": "input_conflict", "rubric": version,
                  "story_audit": {"findings": ["PRIVATE_FIXTURE"]}},
        "result": {"rewritten_text": "PRIVATE_FIXTURE"}}))
    row = Collector(tmp_path)._round(Path(ARTIFACT))
    assert row["rubric"] == version
    assert row["candidates"][0]["gates"] == {"input_conflict": 1}
    assert "PRIVATE_FIXTURE" not in json.dumps(row)


def test_policy_redaction(tmp_path):
    folder = tmp_path / "runs/novel_prose/rewrite-research/fixture/round-000001"
    folder.mkdir(parents=True)
    report = folder / "report.json"
    row = dict(action="confirm", reason="copy", selection="long", version="a"*12,
               assigned=5, base=1, challenger=3, remaining=3, private=TOKEN)
    data = dict(version="offline-policy-v1", policy=dict(active="a"*12, rollback="b"*12,
                budget=dict(writer=5, judge=25), simulation=True, trace=[row], raw=TOKEN))
    report.write_text(json.dumps(data))
    collector = Collector(tmp_path)
    result = collector.experience_summary()["policy"]
    assert result["trace"][0]["remaining"] == 3
    assert TOKEN not in str(result)
    assert collector._round(folder.relative_to(tmp_path))["policy"] == result
    row["action"] = TOKEN
    report.write_text(json.dumps(data))
    assert "policy" not in collector.experience_summary()


def test_sealed_live_loop_public_fields(tmp_path):
    folder="runs/novel_prose/rewrite-research/new-rd"
    status=dict(version="sealed-loop-v1",started=100,elapsed=3,round=4,pending=1,remaining=0,
                experience_delta=1,mode="exploration_mode",reason="quota",action="pause",offline=False,
                lever="temperature",usage=dict(research=5,judge=4,writer=10),
                caps=dict(research=6,judge=12,writer=15),counts=dict(fidelity=3,fidelity_uncertain=1,
                skipped=6,private="private text"),hypothesis="private text")
    collector=Collector(tmp_path)
    write(tmp_path,folder+"/loop-status.json",json.dumps(status))
    result=collector.experience_summary()["loop"]
    assert result["reason"]=="quota" and result["usage"]["writer"]==10
    assert result["counts"]["fidelity_uncertain"]==1
    assert "private" not in json.dumps(result)
    for corrupt in [dict(reason="never export untrusted text"),dict(usage=[]),dict(lever="unknown")]:
        write(tmp_path,folder+"/loop-status.json",json.dumps(status|corrupt))
        assert "loop" not in collector.experience_summary()


def test_v3_independent_campaign_paths_redact_status(tmp_path):
    status = dict(version="sealed-loop-v3", started=1, elapsed=1, round=5, pending=0, remaining=0,
                  experience_delta=1, mode="exploration_mode", reason="two_losses", action="rollback",
                  lever="calls", usage={}, caps={}, counts={}, private="hidden",
                  dispatch=dict(in_flight_reservations=0, completed_dispatches=53, refused_dispatches=1))
    for subdir in ("rehearsal","live-screen"):
        folder="runs/rewrite-research/rd-v2/"+subdir+"/demo"
        write(tmp_path,folder+"/loop-status.json",json.dumps(status|dict(offline=subdir=="rehearsal")))
        value=Collector(tmp_path).experience_summary()["loop"]
        assert value["dispatch"]["completed_dispatches"]==53
        assert "hidden" not in json.dumps(value)
