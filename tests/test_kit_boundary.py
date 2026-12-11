"""Kit modules that the scorer may run for a team (organiser decision 5 Dec, option a) must see
only what a submission sees: camera images, robot readings and the published calibration.
They must not import the simulator or the scene/env code, which could read true poses."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "raise26_challenge"
SCORER_KIT_MODULES = ["perception.py", "task_planner.py", "motion_planner.py", "kinematics.py"]
FORBIDDEN = ("mujoco", "mujoco_playground", "jax", "brax",
             "raise26_challenge.scene", "raise26_challenge.env_train", "raise26_challenge.env_full",
             "raise26_challenge.layouts", "raise26_challenge.obstacles", "private")


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            yield from (f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
            yield "__import__"


@pytest.mark.parametrize("name", SCORER_KIT_MODULES)
def test_scorer_kit_modules_cannot_reach_the_simulator(name):
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"{name} not written yet")
    bad = [m for m in _imports(path)
           if m == "__import__" or any(m == f or m.startswith(f + ".") for f in FORBIDDEN)]
    assert not bad, f"{name} imports {bad}"
