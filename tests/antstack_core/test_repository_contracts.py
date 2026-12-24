"""Contract tests for repository entrypoints and generated folder guides."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = ROOT / "tests" / "run_all_tests.py"
DOCS_TOOL_PATH = ROOT / "tools" / "ensure_folder_docs.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_json_ce_script_manifest_exists() -> None:
    scripts = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["scripts"]
    parts = scripts["ce"].split()
    manifest = ROOT / parts[-1]
    assert manifest.is_file(), f"bun run ce points at missing manifest: {manifest}"


def test_run_all_tests_rejects_empty_component(tmp_path: Path) -> None:
    runner_module = _load_module("run_all_tests_for_contract", RUNNER_PATH)
    runner = runner_module.TestRunner(project_root=tmp_path)
    returncode, output = runner.run_component_tests("ant_stack")
    assert returncode != 0
    assert "No test files found" in output


def test_run_all_tests_cli_rejects_absent_component() -> None:
    result = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--component", "ant_stack"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "No test files found" in result.stdout + result.stderr


def test_default_test_components_have_collectable_tests() -> None:
    runner_module = _load_module("run_all_tests_defaults", RUNNER_PATH)
    runner = runner_module.TestRunner(project_root=ROOT)
    for component in runner.default_components:
        assert runner.find_test_files(component), f"empty default component: {component}"


def test_folder_doc_commands_reference_existing_python_scripts() -> None:
    docs_tool = _load_module("ensure_folder_docs_for_contract", DOCS_TOOL_PATH)
    missing = []
    for rel, meta in docs_tool.DIRECTORIES.items():
        for match in re.findall(r"(?:scripts|tools)/[A-Za-z0-9_./-]+\.py", meta["commands"]):
            if not (ROOT / match).is_file():
                missing.append((rel, match))
    assert not missing, f"folder guide commands reference missing scripts: {missing}"
