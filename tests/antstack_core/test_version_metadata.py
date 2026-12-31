"""Check source version metadata without importing or building the package."""

import ast
import json
import re
import tomllib
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_source_and_tooling_agree_with_editable_lock() -> None:
    project = tomllib.loads(read("pyproject.toml"))["project"]
    version = project["version"]
    assert re.fullmatch(r"[0-9]{4}\.[0-9]{2}\.[0-9]{2}", version)
    date.fromisoformat(version.replace(".", "-"))
    tree = ast.parse(read("antstack_core/__init__.py"))
    versions = [
        ast.literal_eval(stmt.value)
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in stmt.targets)
    ]
    assert versions == [version]
    locked = tomllib.loads(read("uv.lock"))["package"]
    editable = [p for p in locked if p["name"] == project["name"]]
    assert len(editable) == 1 and editable[0]["source"] == {"editable": "."}
    assert editable[0]["version"] == ".".join(str(int(part)) for part in version.split("."))
    tooling = json.loads(read("package.json"))
    assert tooling["private"] is True and tooling["version"] == version


def test_planned_and_published_editions_have_distinct_records() -> None:
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    citation = yaml.safe_load(read("CITATION.cff"))
    metadata = json.loads(read("codemeta.json"))
    manuscript = yaml.safe_load(read("docs/manuscript/config.yaml"))
    assert citation["version"] == metadata["version"] == manuscript["paper"]["version"] == version
    assert metadata["license"] == f"https://spdx.org/licenses/{citation['license']}"
    lines = read("CHANGELOG.md").splitlines()
    assert "## [3.0.1] - 2026-12-26" in lines
    assert read("docs/releases/v3.0.1.md").splitlines()[0] == "# v3.0.1 — 2026-12-26"
    entries = [line for line in lines if re.match(r"^## \[[0-9]", line)]
    current = [line for line in entries if line.startswith(f"## [{version}]")]
    assert current == entries[:1] and len(current) == 1
    if "date-released" in citation:
        published = date.fromisoformat(str(citation["date-released"])).isoformat()
        assert current == [f"## [{version}] - {published}"]
        assert published in read(f"docs/releases/v{version}.md").splitlines()[0]
    else:
        assert current == [f"## [{version}] (planned)"]
        assert manuscript["publication"]["release_status"] == "unreleased"
        assert not (ROOT / f"docs/releases/v{version}.md").exists()
