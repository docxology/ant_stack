"""Byte-identity regression tests for committed completed evidence capsules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _completed_capsules() -> list[Path]:
    capsules = []
    for manifest_path in sorted((ROOT / "outputs").glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("complete") is True:
            capsules.append(manifest_path.parent)
    return capsules


COMPLETED_CAPSULES = _completed_capsules()


def test_completed_capsules_are_present() -> None:
    assert COMPLETED_CAPSULES, "expected at least one completed evidence capsule"


@pytest.mark.parametrize(
    "capsule", COMPLETED_CAPSULES, ids=lambda path: path.name
)
def test_completed_capsule_manifest_matches_checked_out_bytes(capsule: Path) -> None:
    manifest = json.loads((capsule / "manifest.json").read_text(encoding="utf-8"))
    mismatches = []
    for artifact in manifest["artifacts"]:
        data = (capsule / artifact["path"]).read_bytes()
        if (
            len(data) != artifact["bytes"]
            or hashlib.sha256(data).hexdigest() != artifact["checksum"]
        ):
            mismatches.append(artifact["path"])
    assert not mismatches, (
        f"{capsule.name} artifacts diverge from manifest.json: {mismatches}"
    )


@pytest.mark.parametrize(
    "capsule", COMPLETED_CAPSULES, ids=lambda path: path.name
)
def test_completed_capsule_inventory_matches_checked_out_bytes(capsule: Path) -> None:
    inventory = json.loads(
        (capsule / "provenance" / "output_inventory.json").read_text(encoding="utf-8")
    )
    mismatches = []
    for artifact in inventory["artifacts"]:
        data = (capsule / artifact["path"]).read_bytes()
        if (
            len(data) != artifact["bytes"]
            or hashlib.sha256(data).hexdigest() != artifact["checksum"]
        ):
            mismatches.append(artifact["path"])
    assert not mismatches, (
        f"{capsule.name} artifacts diverge from output_inventory.json: {mismatches}"
    )
