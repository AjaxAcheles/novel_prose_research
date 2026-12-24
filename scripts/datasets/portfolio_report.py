"""Publish metadata-only provenance and a file-by-file acquisition report."""
import argparse
import json
import shutil
from pathlib import Path

from .acquire_portfolio import inspect, save, verify
from .fetch import budget
from .registry import LOCK, ROOT


def publish(progress=False):
    lock = json.loads(LOCK.read_text())
    if progress:
        provenance = json.loads((ROOT / "acquisition.json").read_text())
        for name in ("early-verification.json", "paws-verification.json", "helpsteer3-verification.json"):
            path = ROOT / name
            if path.exists():
                for source, entry in json.loads(path.read_text()).items():
                    provenance.setdefault(source, entry)
        from . import portfolio_checks
        for sidecar, source, asset in [
            ("wqrm-head-verification.json", "wqrm", "heads.pth"),
            ("constory-prompts-verification.json", "constory", "prompts.parquet"),
            ("constory-stories-verification.json", "constory", "stories.parquet"),
        ]:
            path = ROOT / sidecar
            if path.exists() and source in provenance:
                provenance[source]["files"].setdefault(asset, json.loads(path.read_text()))
        for path in sorted(ROOT.glob("intake/clipper/*/data/*.parquet")):
            revision = path.parents[1].name
            entry = provenance.setdefault("clipper", {"revision": revision, "files": {},
                                                     "repo": "chtmp223/CLIPPER", "user_authorized": True})
            name = f"data/{path.name}"
            if name in entry["files"]:
                continue
            metadata = path.parents[1] / ".cache/huggingface/download" / (name + ".metadata")
            if not metadata.exists():
                continue
            commit, etag, *_ = metadata.read_text().splitlines()
            if commit != revision or len(etag) != 64:
                continue
            size, sha = verify(path, path.stat().st_size, etag)
            entry["files"][name] = {"path": str(path.relative_to(ROOT)), "bytes": size, "sha256": sha,
                                    "sha256_verified_against_upstream": True, **inspect(path)}
        smoke = ROOT / "wqrm-smoke.json"
        if smoke.exists():
            provenance["wqrm"]["checks"] = json.loads(smoke.read_text())
        for name, check in [("lamp", portfolio_checks.lamp), ("storysumm", portfolio_checks.storysumm)]:
            provenance[name]["checks"] = check(ROOT, provenance[name])
        for name in ("litbank", "squality", "clipper-chapters"):
            provenance[name]["overlap"] = portfolio_checks.book_archives(ROOT, name, provenance[name])
        for source, check in (("helpsteer3", portfolio_checks.helpsteer), ("scp", portfolio_checks.scp),
                              ("plagia", portfolio_checks.plagia), ("constory", portfolio_checks.constory)):
            if source in provenance:
                try:
                    provenance[source]["checks"] = check(ROOT, provenance[source])
                except (ImportError, KeyError, OSError) as exc:
                    provenance[source]["check_issue"] = str(exc)
        tmas = ROOT / "tmas-verification.json"
        if tmas.exists():
            provenance["tmas"]["checks"] = json.loads(tmas.read_text())
        provenance.setdefault("wpb", {"files": {}, "overlap": {"rows": 39, "groups": 13}})
        for asset in lock["assets"]:
            source = asset["source"]
            entry = provenance.setdefault(source, {"files": {}})
            entry["files"].setdefault(asset["path"], {**asset, "path":
                f"raw/{source}/{asset['revision']}/{asset['path']}"})
    else:
        provenance = json.loads((ROOT / "provenance.json").read_text())
        lock["portfolio_acquisition"] = provenance
        save(LOCK, lock)
    report = Path("runs/portfolio/full-intake")
    report.mkdir(parents=True, exist_ok=True)
    usage = budget(ROOT, 0)
    free = shutil.disk_usage(ROOT).free
    lines = ["# Portfolio acquisition" + (" · snapshot while transfers run" if progress else ""), "", f"Store: `{ROOT}`", "",
             f"Cache bytes: {usage:,}. Available filesystem bytes: {free:,}.", "",
             "All paths below are relative to the store. SHA-256 lists the local file digest.",
             "Publisher SHA-256 comparisons, where available, are recorded in provenance.json.", "",
             "| Source | Path | Bytes | Rows | SHA-256 | Schema or status |",
             "|---|---|---:|---:|---|---|"]
    for name, entry in provenance.items():
        if entry.get("issue"):
            lines.append(f"| {name} | {entry.get('url', entry['repo'])} | | | | {entry['issue']} |")
        for row in entry["files"].values():
            detail = row.get("issue") or row.get("schema") or row.get("format") or "non-tabular"
            detail = str(detail).replace("\n", "<br>").replace("|", "\\|")
            lines.append(f"| {name} | `{row['path']}` | {row.get('bytes', '')} | "
                         f"{row.get('rows', '')} | {row.get('sha256', '')} | {detail} |")
    lines.extend(["", "## Source checks", "", "```json", json.dumps(
        {name: {key: row[key] for key in ("checks", "overlap", "check_issue") if key in row}
         for name, row in provenance.items()}, indent=2), "```", ""])
    (report / ("PROGRESS.md" if progress else "REPORT.md")).write_text("\n".join(lines))
    save(report / ("progress.json" if progress else "provenance.json"), provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", action="store_true")
    publish(parser.parse_args().progress)
