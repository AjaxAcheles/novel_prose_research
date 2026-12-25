"""Read-only CLI roles for the watch. The frozen v5 judge path stays unchanged."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from harness2.core.proposer import ProposerError
from harness2.native_cli import cli_errors, json_records

from scripts import candidate_isolation as iso
from scripts.prose_common import read_json, write_json
from scripts.research_cases import digest
from scripts.story_contract import JUDGE

ASTRA = "codex_cli/gpt-6.3-astra"
RESEARCH = {
    "propose": (ASTRA, "high"),
    "propose-repair": (ASTRA, "high"),
    "reflect": (ASTRA, "medium"),
    "reflect-repair": (ASTRA, "medium"),
    "compose": (JUDGE, "high"),
}


SPRINT = "codex-sprint-01"
TERRA = "codex_cli/gpt-6.1-terra"


def spec(resource, stage, *, sprint=None):
    if sprint is not None:
        if sprint != SPRINT:
            raise ValueError("Unknown isolated campaign")
        if resource == "writer" and re.fullmatch(r"prose-[a-f0-9]{64}", stage):
            return TERRA, "medium"
        spec(resource, stage)  # default allowlist of judge and procedural stages
        return ASTRA, "high"
    if resource == "judge" and re.fullmatch(r"(rating|fidelity)-[a-f0-9]{64}", stage):
        return JUDGE, "medium"
    if resource == "research" and stage in RESEARCH:
        return RESEARCH[stage]
    raise ValueError("Unapproved watch role")


def options(stage, *, resource="research", sprint=None):
    """Specialize the same read-only isolated CLI profile, not the judge implementation."""
    model, effort = spec(resource, stage, sprint=sprint)
    args = iso._codex_options(model.split("/", 1)[1], edit=False)
    positions = [i for i, s in enumerate(args) if s.startswith("model_reasoning_effort=")]
    if len(positions) != 1 or args[positions[0] - 1] != "-c":
        raise ValueError("Unexpected CLI effort arguments")
    args[positions[0]] = f'model_reasoning_effort="{effort}"'
    validate_args(resource, stage, args, sprint=sprint)
    return args


def validate_args(resource, stage, args, *, sprint=None):
    model, effort = spec(resource, stage, sprint=sprint)
    if (
        args.count("--model") != 1
        or args[args.index("--model") + 1] != model.split("/", 1)[1]
        or [a for a in args if a.startswith("model_reasoning_effort=")]
        != [f'model_reasoning_effort="{effort}"']
        or 'web_search="disabled"' not in args
        or 'forced_login_method="chatgpt"' not in args
        or "permissions.evolution.network.enabled=false" not in args
    ):
        raise ValueError("CLI role changed")
    return digest(args)


def valid(proof, resource, stage, prompt, reply, *, sprint=None):
    model, effort = spec(resource, stage, sprint=sprint)
    args = (
        options(stage, resource=resource, sprint=sprint)
        if sprint or resource == "research"
        else iso._codex_options(model.split("/", 1)[1], edit=False)
    )
    return (
        proof.get("model") == model.split("/", 1)[1]
        and (not sprint or proof.get("campaign") == sprint)
        and proof.get("channel") == "codex_cli"
        and proof.get("reasoning_effort") == effort
        and proof.get("role") == stage
        and proof.get("returncode") == 0
        and proof.get("answer") == reply
        and bool(reply.strip())
        and proof.get("argv_digest") == validate_args(resource, stage, args, sprint=sprint)
        and proof.get("prompt_digest") == digest(prompt)
    )


def research(stage, prompt, audit, timeout):
    return codex_isolated("research", stage, prompt, audit, timeout)


def codex_isolated(resource, stage, prompt, audit, timeout, *, sprint=None):
    """Isolated read-only profile. Every call gets an empty mount and fresh CLI home."""
    executable = shutil.which("codex")
    auth = Path.home() / ".codex/auth.json"
    if not executable or not auth.is_file():
        raise ValueError("Missing subscription CLI")
    binary = Path(executable).resolve()
    args = options(stage, resource=resource, sprint=sprint)
    with tempfile.TemporaryDirectory(prefix="prose-research-cli-") as tmp:
        folder = Path(tmp)
        home = folder / "login"
        home.mkdir(mode=0o700)
        shutil.copyfile(auth, home / "auth.json")
        work = folder / "blank"
        work.mkdir()
        command = iso._namespace(network=True)
        iso._mount_reference_pool(command, {})
        for name in ("ssl/certs", "resolv.conf", "hosts", "nsswitch.conf"):
            item = Path("/etc") / name
            if item.exists():
                command += ["--ro-bind", str(item.resolve()), str(item)]
        command += [
            "--ro-bind",
            str(binary.parent),
            "/opt/codex-bin",
            "--bind",
            str(home),
            "/auth",
            "--setenv",
            "CODEX_HOME",
            "/auth",
            "--ro-bind",
            str(work),
            "/work/sandbox_candidate",
            "--chdir",
            "/work/sandbox_candidate",
            f"/opt/codex-bin/{binary.name}",
            "exec",
            *args,
            "-",
        ]
        try:
            proc = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            if sprint:
                model, effort = spec(resource, stage, sprint=sprint)
                write_json(
                    audit,
                    dict(
                        channel="codex_cli",
                        model=model.split("/", 1)[1],
                        reasoning_effort=effort,
                        returncode=-9,
                        answer="",
                        terminal="timeout",
                        campaign=sprint,
                    ),
                )
                raise ProposerError("terminal timeout") from None
            raise
    events = list(json_records(proc.stdout or ""))
    answers = [
        iso.redact(r["item"]["text"])
        for r in events
        if r.get("type") == "item.completed" and r.get("item", {}).get("type") == "agent_message"
    ]
    model, effort = spec(resource, stage, sprint=sprint)
    # The CLI does not always echo a backend model. These fields attest the
    # actual invocation. Do not substitute requested settings for a reported ID.
    reported = {r[k] for r in events for k in ("model", "model_id") if isinstance(r.get(k), str)}
    if reported and reported != {model.split("/", 1)[1]}:
        raise ValueError("Unexpected model metadata")
    backend_efforts = {
        r.get("reasoning_effort") for r in events if isinstance(r.get("reasoning_effort"), str)
    }
    if backend_efforts and backend_efforts != {effort}:
        raise ValueError("Unexpected reasoning metadata")
    warning = False
    if sprint:
        warnings = [
            str(r.get("message", ""))
            for r in events
            if r.get("type") in ("warning", "error", "rate_limit")
        ]
        warning = bool(
            re.search(
                r"usage limit|quota exhausted|rate limit exceeded|limit resets|resets at|remaining usage|usage.*reset|429 too many",
                proc.stderr + " " + " ".join(warnings),
                re.I,
            )
        )
    write_json(
        audit,
        dict(
            channel="codex_cli",
            model=args[args.index("--model") + 1],
            reasoning_effort=effort,
            returncode=proc.returncode,
            answer=answers[-1] if answers else "",
            reported_model=next(iter(reported), None),
            reported_effort=next(iter(backend_efforts), None),
            **(dict(campaign=sprint, quota_warning=warning) if sprint else {}),
        ),
    )
    if proc.returncode or not answers:
        # Never retain stderr, the account identifier or raw provider errors.
        msg = cli_errors(proc)
        quota = re.search(r"quota|usage limit|rate limit|\b429\b", msg, re.I)
        raise ProposerError("quota" if quota or warning else "CLI returned no usable reply")
    return answers[-1]


def invoke(resource, stage, prompt, audit, timeout, *, sprint=None):
    model, effort = spec(resource, stage, sprint=sprint)
    args = (
        options(stage, resource=resource, sprint=sprint)
        if sprint or resource == "research"
        else iso._codex_options(model.split("/", 1)[1], edit=False)
    )
    seal = validate_args(resource, stage, args, sprint=sprint)
    try:
        if sprint:
            answer = codex_isolated(resource, stage, prompt, audit, timeout, sprint=sprint)
        elif resource == "judge":
            with tempfile.TemporaryDirectory() as tmp:
                answer = iso.codex_isolated(
                    JUDGE,
                    prompt,
                    candidate=Path(tmp),
                    sources={},
                    audit=audit,
                    edit=False,
                    timeout=timeout,
                    retry_quota=False,
                )
        else:
            answer = research(stage, prompt, audit, timeout)
    finally:
        if audit.is_file():
            proof = read_json(audit)
            if (
                proof.get("channel") != "codex_cli"
                or proof.get("model") != model.split("/", 1)[1]
                or proof.get("reasoning_effort") != effort
            ):
                raise ValueError("Role receipt mismatch")
            write_json(audit, proof | dict(role=stage, argv_digest=seal, prompt_digest=digest(prompt)))
    return answer
