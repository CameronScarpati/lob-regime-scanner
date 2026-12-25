"""Run the code cells of every notebook, so that a broken one fails the suite."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parent.parent / "notebooks").glob("*.ipynb"))

# Figures are built but not displayed, which would need a browser.
PREAMBLE = """
from plotly.basedatatypes import BaseFigure

BaseFigure.show = lambda self, *args, **kwargs: None
"""


def test_the_notebooks_are_found():
    assert len(NOTEBOOKS) >= 4


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_runs(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]

    # A new process gives the generated data the same random state as a fresh kernel.
    run = subprocess.run(
        [sys.executable, "-"],
        input="\n\n".join([PREAMBLE, *code]),
        cwd=path.parent,
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )

    assert run.returncode == 0, run.stderr[-3000:]
