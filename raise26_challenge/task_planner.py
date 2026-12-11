"""Task planner (kit module, fixed): which cube goes to which slot next.

Rules (published):
  * Build order: green row (row 0) from column 0 to 2, then white (row 1), then saffron (row 2).
    Column 0 is the -y end of the wall (the front viewer's left).
  * A slot can be built only when the slot below it is filled (a cube needs support).
  * Each slot takes the nearest (to the slot, in the table plane) unplaced cube of its colour.
  * Cubes the policy has given up on (e.g. unreachable inside a trap) are excluded. Perception
    does not name cubes, so given-up cubes are remembered by position.
  * If no usable cube of the right colour is left, the slot is skipped (reported as blocked) and
    the slots above it become unbuildable. (Organiser to confirm, see docs/STATUS.md.)
  * Placement check: a wall cube whose top face is well visible (fill >= CHECK_FILL) fills its
    slot only within CHECK_POS and CHECK_YAW (near the scoring tolerances); a partly hidden one
    (lower fill: its pose is unreliable) within FILLED_TOL. A wall cube that fails the check
    leaves its slot misplaced: not filled, not rebuildable (the cube is in the way), so the slot
    and the slots above it are blocked; the slots below it count as filled (it rests on them).

Works purely on perception output; the planner keeps only the give-up memory between calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raise26_challenge.perception import COLOURS, CubeDetection, Perception, StackArea

N_ROWS = N_COLS = 3
BUILD_ORDER = tuple(f"slot_r{r}_c{c}" for r in range(N_ROWS) for c in range(N_COLS))
FILLED_TOL = 0.015       # partly hidden wall cube: within this distance (xy) of a slot centre fills it
# Placement check for well visible wall cubes (10 Dec, from 1188 perceived wall cubes with ground
# truth: catches 97 of 293 truly misplaced cubes, was 59, while rejecting the same 12 of 895 good
# ones; tilted cubes are not visible from above). Kit rules, not scoring numbers.
CHECK_FILL = 0.75        # top face at least this visible: its measured pose is trusted
CHECK_POS = 0.012        # m, xy distance to the slot centre
CHECK_YAW = np.deg2rad(11.0)
WALL_SLOT_RADIUS = 0.030  # a wall cube this close (xy) to a slot centre occupies that slot
GIVE_UP_RADIUS = 0.025   # a detection within this distance of a given-up cube is that cube


def slot_rc(slot: str) -> tuple[int, int]:
    return int(slot[6]), int(slot[9])


@dataclass
class Task:
    slot: str
    colour: str
    slot_pos: np.ndarray     # slot centre (cube centre when placed), world
    slot_yaw: float          # stacking-area yaw
    cube: CubeDetection      # the cube to fetch


@dataclass
class Plan:
    task: Task | None                  # next task, or None if nothing more can be built
    filled: list[str]                  # slots seen as filled (placement check passed)
    blocked: list[str]                 # slots that cannot be built (no usable cube / no support / misplaced)
    done: bool                         # every slot filled
    misplaced: list[str] = field(default_factory=list)   # slots holding a cube that failed the check


@dataclass
class TaskPlanner:
    given_up: list[np.ndarray] = field(default_factory=list)
    strict: bool = True      # placement check on (False: any wall cube within FILLED_TOL fills its slot)

    def give_up(self, cube_pos) -> None:
        """Mark the cube at this position as unusable for the rest of the episode."""
        self.given_up.append(np.asarray(cube_pos, float)[:2].copy())

    def _is_given_up(self, det: CubeDetection) -> bool:
        return any(np.linalg.norm(det.pos[:2] - g) < GIVE_UP_RADIUS for g in self.given_up)

    @staticmethod
    def check_slots(perc: Perception, strict: bool = True) -> tuple[set[str], set[str]]:
        """(filled, misplaced) slots according to perception. Each wall cube seen on the platform
        is matched to the nearest slot of its colour's row; only the top cube of each column is
        visible, so the slots below a seen cube count as filled."""
        if perc.stack is None:
            return set(), set()
        slots = perc.stack.slots()
        filled, misplaced = set(), set()
        for det in perc.cubes:
            if not det.on_platform:
                continue
            row = COLOURS.index(det.colour)
            col = min(range(N_COLS), key=lambda c: np.linalg.norm(det.pos[:2] - slots[f"slot_r{row}_c{c}"][:2]))
            slot = f"slot_r{row}_c{col}"
            dist = float(np.linalg.norm(det.pos[:2] - slots[slot][:2]))
            if dist > (WALL_SLOT_RADIUS if strict else FILLED_TOL):
                continue
            if strict and det.fill >= CHECK_FILL:
                d_yaw = abs((det.yaw - perc.stack.yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
                good = dist <= CHECK_POS and d_yaw <= CHECK_YAW
            else:
                good = dist <= FILLED_TOL
            filled.update(f"slot_r{r}_c{col}" for r in range(row))
            (filled if good else misplaced).add(slot)
        return filled - misplaced, misplaced

    @staticmethod
    def filled_slots(perc: Perception) -> set[str]:
        """Slots filled according to perception (placement check passed)."""
        return TaskPlanner.check_slots(perc)[0]

    def plan(self, perc: Perception) -> Plan:
        if perc.stack is None:
            return Plan(None, [], list(BUILD_ORDER), False)
        stack: StackArea = perc.stack
        slots = stack.slots()
        filled, misplaced = self.check_slots(perc, self.strict)
        free = [d for d in perc.cubes if not d.on_platform and not self._is_given_up(d)]
        # simulate the rest of the build in order, reserving cubes, so that only slots that truly
        # cannot be built are reported as blocked; the first slot that will be filled is the task
        will_fill, reserved, blocked = set(), set(), []
        task = None
        for slot in BUILD_ORDER:
            if slot in filled:
                continue
            if slot in misplaced:
                blocked.append(slot)              # a misplaced cube is in the way
                continue
            r, c = slot_rc(slot)
            below = f"slot_r{r - 1}_c{c}"
            if r > 0 and below not in filled and below not in will_fill:
                blocked.append(slot)              # no support below, ever
                continue
            cands = [i for i, d in enumerate(free) if d.colour == COLOURS[r] and i not in reserved]
            if not cands:
                blocked.append(slot)              # no usable cube of this colour left
                continue
            best = min(cands, key=lambda i: np.linalg.norm(free[i].pos[:2] - slots[slot][:2]))
            reserved.add(best)
            will_fill.add(slot)
            if task is None:
                task = Task(slot, COLOURS[r], slots[slot], stack.yaw, free[best])
        return Plan(task, sorted(filled), blocked, len(filled) == len(BUILD_ORDER), sorted(misplaced))
