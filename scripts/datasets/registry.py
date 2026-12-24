"""Explicit intake boundary. Unlisted sources have no privileges."""
import json
from pathlib import Path

ROOT = Path.home() / "Downloads/temp/Datasets/harness2-portfolio"
LOCK = Path(__file__).with_name("manifest.json")
FILE_LIMIT = 5 * 2**30
TOTAL_LIMIT = 15 * 2**30
RESERVE = 30 * 2**30
CATALOG = {
    "lamp": ("salesforce/creativity_eval", "BSD-3-Clause repository", "evaluation only"),
    "wpb": ("m-a-p/Writing-Preference-Bench", "Apache-2.0 card", "evaluation only"),
    "tmas": ("google-deepmind/tell_me_a_story", "check separate story terms", "sealed builder"),
    "storysumm": ("melaniesubbiah/storysumm", "MIT repository", "evaluation only"),
    "antislop": ("sam-paech/auto-antislop", "check submodule", "code review"),
    "litbank": ("dbamman/litbank", "review underlying works", "group audit"),
    "paws": ("google-research-datasets/paws", "other", "partition audit"),
    "helpsteer3": ("nvidia/HelpSteer3", "CC-BY-4.0 card", "partition audit"),
    "constory-meta": ("jayden8888/ConStory-Bench", "pending", "metadata only"),
    "wqrm": ("Salesforce/WQRM", "pending", "metadata only"),
}
# Phase 0 exercises the complete intake path on the first two public releases.
# Further assets need their own approved paths, schemas and review.
FILES = {
    "lamp": ("3d029879df6878f611363db88cc02d465699bc51",
             {"WritingRewards/WQ-benchmark-data/wq_lamp-test.json": 6318948}),
    "wpb": ("676d7114ce37ad5d8eff5b39f3648b855730bf77",
            {"WP_bench_english-1.json": 9036937, "WP_bench_english-2.json": 10039340}),
}


def inventory():
    for name, (revision, paths) in FILES.items():
        repo, license_note, usage = CATALOG[name]
        base = (f"https://raw.githubusercontent.com/{repo}/{revision}/" if name == "lamp"
                else f"https://huggingface.co/datasets/{repo}/resolve/{revision}/")
        for path, size in paths.items():
            yield dict(source=name, revision=revision, path=path, bytes=size,
                       url=base + path, license=license_note, usage=usage)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
