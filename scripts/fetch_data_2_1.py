"""Download, verify and extract the Data 2.1 master dataset.

The complete ``data/master/v0.1.0`` tree is published as a compressed GitHub
release asset because the uncompressed JSONL is ~419 MB. This script is the
supported way to restore it; the repository only tracks the manifest, audit
reports, feature schemas and shared split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_FILE = ROOT / "data" / "master" / "v0.1.0.release.json"
TARGET = ROOT / "data" / "master" / "v0.1.0"


def load_release() -> dict:
    if not RELEASE_FILE.exists():
        raise SystemExit(f"missing {RELEASE_FILE.relative_to(ROOT)}")
    release = json.loads(RELEASE_FILE.read_text())
    for key in ("asset", "url", "sha256", "size_bytes", "required_files"):
        if key not in release:
            raise SystemExit(f"{RELEASE_FILE.name} is missing {key!r}")
    return release


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> int:
    request = urllib.request.Request(
        url, headers={"User-Agent": "openplastic-benchmark-data-fetch"}
    )
    with urllib.request.urlopen(request) as response, destination.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        seen = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            seen += len(chunk)
            if total:
                print(
                    f"\r  {seen / 1048576:5.1f} / {total / 1048576:5.1f} MB",
                    end="",
                    file=sys.stderr,
                )
    if total:
        print(file=sys.stderr)
    return seen


def safe_extract(archive: Path) -> None:
    root = ROOT.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise SystemExit(f"refusing link member: {member.name}")
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise SystemExit(f"refusing path outside the repository: {member.name}")
        # Python 3.12+ applies its own traversal guard as well.
        kwargs = {"filter": "data"} if sys.version_info >= (3, 12) else {}
        tar.extractall(root, members=members, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download and extract even when the full tree is already present",
    )
    parser.add_argument(
        "--keep-archive",
        type=Path,
        metavar="PATH",
        help="copy the verified archive to PATH before extracting",
    )
    args = parser.parse_args()

    release = load_release()
    required = [TARGET / name for name in release["required_files"]]
    if not args.force and all(path.exists() for path in required):
        print(
            "Data 2.1 is already present at "
            f"{TARGET.relative_to(ROOT)}; use --force to restore it again."
        )
        return 0

    print(f"Downloading {release['asset']}")
    print(f"  {release['url']}")
    with tempfile.TemporaryDirectory(prefix="data-2.1-") as tmp:
        archive = Path(tmp) / release["asset"]
        size = download(release["url"], archive)
        if size != release["size_bytes"]:
            raise SystemExit(
                f"size mismatch: expected {release['size_bytes']} bytes, got {size}"
            )
        digest = sha256(archive)
        if digest != release["sha256"]:
            raise SystemExit(
                "sha256 mismatch:\n"
                f"  expected {release['sha256']}\n"
                f"  got      {digest}"
            )
        print(f"Verified sha256 {digest}")
        if args.keep_archive:
            args.keep_archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(archive, args.keep_archive)
            print(f"Kept archive at {args.keep_archive}")
        print("Extracting into the repository root")
        safe_extract(archive)

    missing = [path.relative_to(ROOT) for path in required if not path.exists()]
    if missing:
        raise SystemExit("archive is incomplete; missing: " + ", ".join(map(str, missing)))
    print(f"Data 2.1 is ready at {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
