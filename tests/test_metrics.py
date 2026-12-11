"""Compactness and placement metric tests."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raise26_challenge import metrics as M  # noqa: E402

ORIGIN = np.array([0.55, 0.30, 0.0])
Q0 = np.array([1.0, 0, 0, 0])
COLOURS = ("green", "white", "saffron")


def ideal_slots(origin=ORIGIN):
    return {f"slot_r{r}_c{c}": (COLOURS[r], origin + [0, 0.04 * (c - 1), 0.02 + 0.04 * r])
            for r in range(3) for c in range(3)}


def wall(slots, jitter=None):
    cubes = []
    for name, (colour, centre) in slots.items():
        p = centre.copy()
        if jitter is not None:
            p = p + jitter(name)
        cubes.append((colour, p, Q0))
    return cubes


def score(cubes, slots=None, yaw=0.0):
    slots = slots or ideal_slots()
    pl = M.match_slots(slots, yaw, cubes)
    placed = [(cubes[i][1], cubes[i][2]) for i in pl.filled.values()]
    ideal = [slots[s][1] for s in pl.filled]
    return pl, M.compactness(placed, ideal, ORIGIN, yaw)


def test_weights_sum_to_100():
    assert sum(M.WEIGHTS.values()) == 100


def test_perfect_wall():
    pl, comp = score(wall(ideal_slots()))
    assert pl.fraction == 1.0 and comp == pytest.approx(1.0)


def test_row_gaps_reduce_compactness():
    # 2 mm gap between columns -> width 124 mm instead of 120 mm
    gaps = lambda n: np.array([0, 0.002 * (int(n[-1]) - 1), 0])
    pl, comp = score(wall(ideal_slots(), gaps))
    assert pl.fraction == 1.0
    assert comp == pytest.approx(120 / 124, rel=1e-6)


def test_overhang_reduces_compactness():
    # middle row shifted 5 mm towards the robot -> depth 45 mm instead of 40 mm
    shift = lambda n: np.array([-0.005 if n.startswith("slot_r1") else 0.0, 0, 0])
    _, comp = score(wall(ideal_slots(), shift))
    assert comp == pytest.approx(40 / 45, rel=1e-6)


def test_tilted_cube_reduces_compactness():
    cubes = wall(ideal_slots())
    a = np.deg2rad(5)  # tilt one top cube about y
    colour, p, _ = cubes[-1]
    cubes[-1] = (colour, p, np.array([np.cos(a / 2), 0, np.sin(a / 2), 0]))
    _, comp = score(cubes)
    assert 0.9 < comp < 1.0


def test_partial_wall_scaled_by_fraction():
    slots = ideal_slots()
    cubes = [c for c, name in zip(wall(slots), slots) if name.startswith("slot_r0")]
    pl, comp = score(cubes)
    assert pl.fraction == pytest.approx(3 / 9) and comp == pytest.approx(3 / 9)


def test_wrong_colour_not_counted():
    cubes = wall(ideal_slots())
    cubes[0] = ("white", cubes[0][1], Q0)  # green slot holds a white cube
    pl, _ = score(cubes)
    assert "slot_r0_c0" not in pl.filled and pl.fraction == pytest.approx(8 / 9)


def test_tolerances():
    slots = ideal_slots()
    cubes = wall(slots)
    colour, p, _ = cubes[0]
    cubes[0] = (colour, p + [0, 0, M.POS_TOL * 1.5], Q0)
    assert "slot_r0_c0" not in score(cubes)[0].filled
    y = np.deg2rad(45)  # 45 deg yaw is the worst case for a 90-deg-symmetric cube
    cubes[0] = (colour, p, np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)]))
    assert "slot_r0_c0" not in score(cubes)[0].filled
    y = np.deg2rad(90)  # 90 deg yaw is the same cube orientation
    cubes[0] = (colour, p, np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)]))
    assert "slot_r0_c0" in score(cubes)[0].filled
