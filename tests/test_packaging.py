"""Tests for the build configuration in setup.py."""

import ast
import os
import re
import runpy
import subprocess
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SETUP_PY = REPO_ROOT / "setup.py"


def _load_ext_modules(monkeypatch):
    """Run setup.py with setup() stubbed out and return its ext_modules."""
    pytest.importorskip("pybind11")
    import setuptools

    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    namespace = runpy.run_path(str(SETUP_PY))
    return namespace["ext_modules"]


def test_cpp_extension_is_optional(monkeypatch):
    ext_modules = _load_ext_modules(monkeypatch)

    assert [ext.name for ext in ext_modules] == ["src.cpp._lob_cpp"]
    assert all(ext.optional for ext in ext_modules)


def test_build_succeeds_without_a_compiler(tmp_path):
    """With CC and CXX pointing at a missing compiler, build_ext warns and skips."""
    pytest.importorskip("pybind11")
    missing = str(tmp_path / "no-such-compiler")
    env = dict(os.environ, CC=missing, CXX=missing)

    result = subprocess.run(
        [
            sys.executable,
            str(SETUP_PY),
            "build_ext",
            "--build-lib",
            str(tmp_path / "lib"),
            "--build-temp",
            str(tmp_path / "temp"),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert not list((tmp_path / "lib").rglob("_lob_cpp*"))


def test_requirements_and_pyproject_name_the_same_lower_bounds():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    needed = set(project["dependencies"])
    optional = set(project["optional-dependencies"]["dev"])
    listed = set((REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").split())

    assert needed <= listed
    assert listed <= needed | optional


def _normalized(name: str) -> str:
    """A package name as the package index compares it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _imported_packages(*folders: str) -> set[str]:
    """Top-level names of every absolute import in the Python files of *folders*."""
    names = set()
    for folder in folders:
        for path in (REPO_ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names |= {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names.add(node.module.split(".")[0])
    return names


def test_every_imported_package_is_declared():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {_normalized(re.match(r"[\w.-]+", line).group()) for line in project["dependencies"]}
    folders = ("src", "data", "dashboard", "scripts")
    outside = _imported_packages(*folders) - set(folders) - sys.stdlib_module_names

    distributions = packages_distributions()
    # pandas loads pyarrow itself to read the Parquet files
    assert {_normalized(distributions[name][0]) for name in outside} == declared - {"pyarrow"}


def test_the_licence_is_an_spdx_expression():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert project["license"] == "MIT"
    # setuptools refuses a licence classifier beside the expression
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]
