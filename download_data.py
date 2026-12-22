"""Fetch the official MovieLens archive, pinning the exact study snapshot."""

import argparse
import hashlib
from pathlib import Path
import ssl
import tempfile
from urllib.request import urlopen

import certifi

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
SHA256 = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"
MD5 = "31a303aabbc519bd33d025e44d6c2570"  # Published by GroupLens.
SIZE = 978_202
ARCHIVE = Path(__file__).resolve().parent / "data" / "ml-latest-small.zip"


def verify_archive(path):
    """Return the pinned bytes, or reject a different snapshot."""
    payload = Path(path).read_bytes()
    observed = hashlib.sha256(payload).hexdigest()
    if len(payload) != SIZE or observed != SHA256:
        raise ValueError(f"Unexpected MovieLens archive: {len(payload)} bytes, SHA-256 {observed}")
    if hashlib.md5(payload, usedforsecurity=False).hexdigest() != MD5:
        raise ValueError("GroupLens MD5 mismatch")
    return payload


def download(archive=ARCHIVE, *, force=False):
    archive = Path(archive)
    if archive.exists() and not force:
        verify_archive(archive)
        return archive

    archive.parent.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(URL, timeout=45, context=context) as response:
        payload = response.read(SIZE + 1)
    # Verify before replacing any existing archive. The temporary file is on the same drive.
    with tempfile.NamedTemporaryFile(delete=False, dir=archive.parent) as file:
        temporary = Path(file.name)
        file.write(payload)
    try:
        verify_archive(temporary)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Fetch and check a fresh copy")
    args = parser.parse_args()
    confirmed = download(force=args.force)
    print(f"Verified {confirmed.name}: {SIZE:,} bytes")
    print(f"SHA-256 {SHA256}")
    print(f"GroupLens MD5 {MD5}")
