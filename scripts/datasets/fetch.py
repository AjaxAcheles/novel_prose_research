"""Bounded public JSON acquisition. No secrets, extraction, or remote code."""
import hashlib
import os
import shutil
import tempfile
import urllib.request
from urllib.parse import urlsplit

from .registry import FILE_LIMIT, TOTAL_LIMIT, RESERVE, inventory, require


def check_url(url):
    part = urlsplit(url)
    require(part.scheme == "https" and part.netloc in {
        "api.github.com", "codeload.github.com", "storage.googleapis.com",
        "raw.githubusercontent.com", "huggingface.co", "cas-bridge.xethub.hf.co",
        "us.aws.cdn.hf.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co"
    }, "unexpected download host")


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def budget(root, additional):
    used = 0
    for path in root.rglob("*"):
        require(not path.is_symlink(), "symlink in cache")
        if path.is_file():
            used += path.stat().st_size
    require(0 <= additional <= TOTAL_LIMIT - used, "working set limit")
    require(shutil.disk_usage(root).free >= RESERVE + additional, "free space reserve")
    return used


def check_sizes(assets):
    total = 0
    for asset in assets:
        size = asset["bytes"]
        require(type(size) is int and 0 < size <= FILE_LIMIT, "unknown or oversized asset")
        total += size
        require(total <= TOTAL_LIMIT, "working set limit")


def acquire(root, asset, expected=None):
    require(asset in list(inventory()), "asset not approved")
    check_sizes(list(inventory()))
    target = root / "raw" / asset["source"] / asset["revision"] / asset["path"]
    size = asset["bytes"]
    budget(root, 0 if target.exists() else size)
    if not target.exists():
        check_url(asset["url"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = os.path.join(tmp, "partial")
            with urllib.request.build_opener(Redirect).open(asset["url"], timeout=45) as response:
                require(response.status == 200 and not response.headers.get("Content-Encoding"),
                        "unexpected encoding or partial response")
                require(int(response.headers.get("Content-Length", size)) == size, "size mismatch")
                with open(path, "xb") as out:
                    while chunk := response.read(65536):
                        require(out.tell() + len(chunk) <= size, "oversized body")
                        require(shutil.disk_usage(root).free >= RESERVE + len(chunk), "disk reserve")
                        out.write(chunk)
                    out.flush()
                    os.fsync(out)
            validate(path, size, expected)
            os.replace(path, target)
    return validate(target, size, expected)


def validate(path, size, expected):
    require(os.stat(path).st_size == size, "size mismatch")
    with open(path, "rb") as stream:
        require(stream.read(512).lstrip().startswith((b"[", b"{")), "expected JSON")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(expected is None or digest == expected, "hash mismatch")
    return digest
