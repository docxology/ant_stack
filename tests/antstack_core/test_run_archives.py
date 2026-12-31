"""Verify archived run identities without extracting or executing their contents."""

import hashlib
import tarfile
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("name", "fingerprint"),
    [
        ("example-run", "c916b266eb95cd6c5fac5cdc7c954a2a1a8303996c022f6db453690bd633986b"),
        ("test-run", "b8abfebb09628004df2078a83dcd9e45696f99f87d6ae51d8d407ad2bdf238ba"),
    ],
)
def test_archived_run(name: str, fingerprint: str) -> None:
    archive = ROOT / "outputs" / name / f"{name}.tar.gz"
    index = (ROOT / "outputs" / "README.md").read_text(encoding="utf-8")
    assert hashlib.sha256(archive.read_bytes()).hexdigest() in index
    entries = []
    with tarfile.open(archive, "r:gz") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            assert member.isfile() and not member.linkname
            assert path.parts[:2] == ("outputs", name)
            assert path.as_posix() == member.name and ".." not in path.parts
            assert member.mode == 0o644
            assert member.uid == member.gid == member.mtime == 0
            assert not member.uname and not member.gname and not member.pax_headers
            payload = stream.extractfile(member)
            assert payload is not None
            digest = hashlib.sha256(payload.read()).hexdigest()
            entries.append(f"{member.name}\0{member.mode:o}\0{digest}\n")
    # SHA-256 of the sorted original Git paths, file modes and content digests.
    assert len(entries) == 82
    assert hashlib.sha256("".join(entries).encode()).hexdigest() == fingerprint
