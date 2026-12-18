"""Smoke-test every project: one epoch on tiny fake data, no downloads, CPU only."""

import importlib.util
from pathlib import Path

import pytest

PROJECTS = sorted((Path(__file__).resolve().parents[1] / "projects").glob("*/main.py"))


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"project_{path.parent.name.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_thirty_projects_are_present():
    assert len(PROJECTS) == 30


@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.parent.name)
def test_project_runs(path, tmp_path):
    module = load(path)
    module.main(
        [
            "--smoke",
            "--device",
            "cpu",
            "--batch-size",
            "16",
            "--data-dir",
            str(tmp_path / "data"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert any((tmp_path / "out").iterdir())
