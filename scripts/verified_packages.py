"""Stage opt-in, versioned NLP dependencies from a locally verified package catalog."""
import hashlib
import os
import re
import shutil
from pathlib import Path

from scripts.prose_common import read_json


def stage_optional_packages(candidate):
    request_path = candidate / "artifacts" / "dependencies.json"
    if not request_path.exists():
        return
    requested = read_json(request_path)
    if (not isinstance(requested, list) or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in requested)
            or len(set(requested)) != len(requested)):
        raise ValueError("Declare distinct optional package IDs")
    catalog_path = os.environ.get("NOVEL_PROSE_VERIFIED_PACKAGES")
    if not catalog_path:
        raise ValueError("Requested packages have no verified local catalog")
    catalog_file = Path(catalog_path).resolve()
    catalog = read_json(catalog_file)
    for package_id in requested:
        package = catalog.get(package_id)
        if not package or not all(package.get(key) for key in ("license", "version", "files")):
            raise ValueError("Optional package lacks verified provenance")
        for relative, checksum in package["files"].items():
            rel = Path(relative)
            if rel.is_absolute() or any(part.startswith(".") for part in rel.parts):
                raise ValueError("Package contains an invalid path")
            source = catalog_file.parent / package_id / rel
            if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(catalog_file.parent):
                raise ValueError("Optional package source is invalid")
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != checksum:
                raise ValueError("Optional package checksum changed")
            destination = candidate / "artifacts" / "vendor" / rel
            if destination.is_symlink() or not destination.resolve().is_relative_to(candidate.resolve()):
                raise ValueError("Optional package destination escapes candidate")
            if destination.exists() and destination.read_bytes() != source.read_bytes():
                raise ValueError("Optional package conflicts with candidate dependency")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
