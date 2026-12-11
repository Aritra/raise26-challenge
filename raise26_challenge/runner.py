"""Episode runner (spec.py v0.2): one policy drives the whole wall at 50 Hz (spec.CTRL_DT).

The same code runs locally (practice scenes) and in the official scorer (private scenes).
Per control step the runner hands the policy the sensor data a physical setup gives (the five
camera images, rendered only if the policy reads them, and the robot readings), applies its
action for SIM_DT x 4 substeps, and records what the metrics need. After the policy says it is
finished (or the time limit), the arm holds still for SETTLE_S and the wall is scored.

Policies:
  OnnxPolicy    a team network with the episode signature (spec.ONNX_INPUTS / ONNX_OUTPUTS).
  KitPipeline   kit perception (bird's-eye for cubes and the wall; corner cameras for the held
                cube) + task planner + motion planner, sequencing a per-cube skill network
                (skill_spec signature). The kit baseline, and any team in kit mode.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from raise26_challenge import episode_scene as ES
from raise26_challenge import kinematics as K
from raise26_challenge import lens as L
from raise26_challenge import metrics as M
from raise26_challenge import motion_planner as MP
from raise26_challenge import perception as P
from raise26_challenge import scene as S
from raise26_challenge import skill_spec
from raise26_challenge import spec
from raise26_challenge.task_planner import BUILD_ORDER, TaskPlanner, slot_rc

SETTLE_S = 2.0                 # wall must stay still this long after the episode
STILL_MOVE = 0.002             # max displacement of a placed cube during the settle (m)
STILL_SPEED = 0.005            # max cube speed at the end of the settle (m/s)
# Safety (organiser, 5 Dec): what counts, and penalty points per event.
TABLE_FORCE_LIMIT = 100.0      # N, robot-table contact normal force
JOINT_LIMIT_MARGIN = 0.01      # rad
SAFETY_POINTS = {"obstacle_contact_steps": 1.0, "cubes_off_table": 5.0,
                 "joint_limit_steps": 0.1, "table_force_steps": 1.0}
# penalties can only cost points (organiser, 10 Dec: no way to make them negative)
assert all(v > 0 for v in SAFETY_POINTS.values()), SAFETY_POINTS


# ------------------------------------------------------------------------------------- sensors
class Sensors:
    """What the policy may read at one control step. Images are rendered on first access."""

    def __init__(self, model, data, renderer, step: int, prev_action: np.ndarray, rows: int):
        self._m, self._d, self._r = model, data, renderer
        self.step, self.rows = step, rows
        self._images = None
        parts = spec.robot_parts(model, data)
        parts.update(joint_target=data.ctrl[:7].copy(), prev_action=prev_action,
                     episode_time=step / spec.EPISODE_TIMEOUT_STEPS)
        self.parts = parts
        self.proprio = spec.build_proprio(**parts)

    @property
    def images(self) -> np.ndarray:
        """uint8 [5, H, W, 3] in spec.CAMERAS order."""
        if self._images is None:
            out = np.empty((len(spec.CAMERAS), spec.IMG_H, spec.IMG_W, 3), np.uint8)
            for i, cam in enumerate(spec.CAMERAS):
                if hasattr(self._r, "feed"):            # lens.FeedRenderer: real (distorted) feeds
                    out[i] = self._r.feed(self._d, cam)
                else:                                   # plain mujoco.Renderer: ideal pinhole
                    self._r.update_scene(self._d, camera=cam)
                    out[i] = self._r.render()
            self._images = out
        return self._images

    def image(self, cam: str) -> np.ndarray:
        return self.images[spec.CAMERAS.index(cam)]


@dataclass
class Command:
    action: np.ndarray        # [ACT_SIZE] in [-1, 1]
    finished: bool = False


# ------------------------------------------------------------------------------------ policies
def _session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1      # deterministic scoring
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class _Net:
    """An ONNX network fed by input name; keeps its recurrent state."""

    def __init__(self, path):
        self.sess = _session(path)
        self.inputs = {i.name: i for i in self.sess.get_inputs()}
        self.outputs = [o.name for o in self.sess.get_outputs()]
        self.state_size = int(self.inputs["state_in"].shape[1]) if "state_in" in self.inputs else 0
        self.reset()

    def reset(self):
        self.state = np.zeros((1, self.state_size), np.float32) if self.state_size else None

    def run(self, feed: dict) -> dict:
        feed = {k: v for k, v in feed.items() if k in self.inputs}
        if self.state is not None:
            feed["state_in"] = self.state
        out = dict(zip(self.outputs, self.sess.run(self.outputs, feed)))
        if self.state is not None:
            self.state = np.asarray(out["state_out"], np.float32)
        return out


class OnnxPolicy:
    """Team network with the episode signature."""

    def __init__(self, path):
        self.net = _Net(path)

    def reset(self, rows: int):
        self.net.reset()

    def act(self, s: Sensors) -> Command:
        feed = {"proprio": s.proprio[None], "rows": np.array([[s.rows]], np.float32)}
        if "images" in self.net.inputs:
            feed["images"] = s.images[None]
        out = self.net.run(feed)
        return Command(np.asarray(out["action"], np.float32).ravel(),
                       spec.decode_finished(out["finished"]))


def plan_stack_xy(perc) -> np.ndarray:
    """Perceived stacking-area centre (x, y)."""
    return np.asarray(perc.stack.pos[:2], float)


class KitPipeline:
    """Kit perception + task planner + motion planner around a per-cube skill network.

    Phases: 'home' (joint-space move to the perceive pose, arm clear of the bird's-eye view)
    -> 'perceive' (bird's-eye image: cubes and wall; task planner picks the next slot and cube;
    obstacle voxels from all five feeds, intersected over the episode; plan_transfer gives the
    cube's transfer path, kept in the task and the log) -> 'approach' (optional, organiser 5 Dec: joint-space moves, from the
    numpy IK, to above the cube at SAFE_Z and then APPROACH_H above it, square to the cube)
    -> 'skill' (the network runs until its done/give-up flag or the skill timeout) -> 'depart'
    (hand straight up to SAFE_Z, gripper open) -> 'home' ... The episode finishes when the task planner has nothing left to build.
    The held cube is tracked from the robot readings (hand pose at the grasp); all five feeds
    are available to the skill network through its optional `images` input.
    """

    APPROACH_H = 0.06          # hand above the cube centre at the hand-over (training mode 1)
    APPROACH_MAX, APPROACH_SLOW = 0.5, 0.15   # |a| limits on the follower: 1.0 / 0.3 rad/s
    BRAKE_STEPS = 20           # most steps spent stopping the arm after a skill
    APPROACH_TIMEOUT = 100     # steps per approach goal

    INHAND_EVERY = 5           # steps between corner-camera held-cube estimates (every step near the slot)
    INHAND_NEAR = 0.04         # m from the target
    # the kit ends the skill itself once the cube was carried near the slot and the gripper has
    # been open for RELEASE_STEPS steps: the skill is trained to a 4 mm tolerance (scoring: 10 mm)
    # and otherwise kept working on a cube it had placed 5-9 mm off, re-grasping and twisting it
    # (seed 303) or knocking it out (seed 300)
    RELEASE_NEAR = 0.03     # m: held-cube estimate this close to the target counts as "at the slot" (estimate errs up to ~1 cm)
    RELEASE_OPEN = 0.03        # m, finger opening counted as released
    RELEASE_STEPS = 3
    # release gate (9 Dec): the skill sometimes opened 12-51 mm above the slot and the dropped cube
    # landed ~3 cm off or turned 30+ deg. While the held cube is over the slot (xy within
    # RELEASE_NEAR) but its estimate is more than GATE_Z above the slot, the kit keeps the fingers
    # closed; after GATE_MAX gated steps it lets the skill open anyway (no deadlock on a bad estimate).
    # Off by default: try 60 on 30 L1 scenes 72/90 cubes with it, 73/90 without; it fires on nearly
    # every cube (the skill starts opening 7-25 mm above the slot and the fingers finish at contact)
    GATE_Z = 0.006
    GATE_MAX = 40
    # wrist alignment (9 Dec): the skill released with the finger closing axis 4-15 deg off the
    # stacking-area x axis (across the row), so cubes landed turned (scoring tolerance 10 deg).
    # While the held cube is over its slot (xy within RELEASE_NEAR, below ALIGN_Z above it) the
    # kit drives joint 7 itself to square the fingers across the row; the skill keeps the rest
    ALIGN_Z = 0.10
    # below this (cube centre above the slot centre) the wrist is held, not turned: turning a cube
    # already beside its neighbour swept a corner into it and left it perched 7-13 mm up (seeds
    # 301/302/309, slot c2)
    ALIGN_HOLD_Z = 0.015
    # kit lift (9 Dec): on a transfer path that crosses an obstacle the skill cut the corner (lifted
    # diagonally, not straight up) and the held cube hit the wall (seed 307 L3: a 17 cm wall at
    # 9 cm). Once the skill has the cube LIFT_TRIGGER off the table, the kit lifts it straight up to
    # the path's top height, then hands back to the skill
    LIFT_TRIGGER = 0.01
    LIFT_SPEED = 0.3           # |a| limit (0.6 rad/s), cube in hand
    ALIGN_GAIN = 0.5           # share of the remaining angle removed per step
    ALIGN_MAX = 0.5            # |joint 7 action| limit (x JOINT_DELTA rad per step)
    REBRANCH_STEP = 0.15    # rad per goal on the joint-space leg to a training-like posture
    REBRANCH_MIN_Z = 0.25   # m: lowest hand height allowed on that leg
    STUCK_MOVE = 0.01       # m: a skill that ends with the cube this close to where it started skips that cube

    def __init__(self, skill_path, perceive_q=None, give_up: bool = True, approach: bool = True,
                 inhand_cameras: bool = True, canonical_frame: bool = False, use_done: bool = True,
                 map_obstacles: bool = True, mirror: bool = False, release_gate: bool = False,
                 wrist_align: bool = True, kit_lift: bool = True,
                 max_row: int = 2, stuck_retries: int = 0, row_spread: float = 0.0,
                 placement_check: bool = True):
        self.net = _Net(skill_path)
        self.obs_size = int(self.net.inputs["obs"].shape[1])      # 66 (spec 0.1) or OBS_SIZE (0.2)
        self.canonical_frame = canonical_frame   # skill obs in the wall-bearing frame (skill_spec)
        self.mirror = mirror                     # walls at -y as their mirror image (skill_spec.mirror_obs)
        self.release_gate = release_gate         # no opening while the held cube is above the slot (GATE_Z)
        self.wrist_align = wrist_align           # kit squares the fingers across the row over the slot
        self.kit_lift = kit_lift                 # kit lifts a held cube straight up over obstacles
        self.max_row = int(max_row)              # highest wall row the skill was trained for (0-2)
        self.stuck_retries = int(stuck_retries)  # extra attempts on a cube that never moved before skipping it
        self.row_spread = float(row_spread)      # m: column c aimed (c - 1) * row_spread along the row
        self.placement_check = placement_check   # task planner's strict placement check (task_planner)
        self.use_approach = approach
        self.inhand_cameras = inhand_cameras
        self.corner_cams = {c: P.Camera.load(c) for c in S.CORNER_CAMERAS}
        self._seg = None
        self._fk = None
        self.use_give_up = give_up          # False: the network's give_up flag is ignored
        self.use_done = use_done            # False: only the kit's release detection / timeout end a skill
        self.cam = P.Camera.load("birdseye")
        self.use_map = map_obstacles
        self.map_cams = {c: P.Camera.load(c) for c in spec.CAMERAS}
        if perceive_q is None:
            m = S.load_model()
            d = mujoco.MjData(m)
            S.reset_home(m, d, "perceive")
            perceive_q = d.ctrl[:7].copy()
        self.q_home = np.asarray(perceive_q, float)

    def reset(self, rows: int):
        # rows above the skill's trained max_row are not attempted (the episode finishes after
        # the rows it can build: no timeouts, no joint-limit hits on untrained slots)
        self.rows = min(rows, getattr(self, "max_row", 2) + 1)
        self.planner = TaskPlanner(strict=getattr(self, "placement_check", True))
        self.phase, self.task, self.log, self.braking = "home", None, [], False
        self.occ, self.height_map = None, None
        self.stuck_count = []                                  # [(xy, attempts)] of cubes that never moved
        self.net.reset()

    # -- phases
    def _home(self, s: Sensors) -> Command:
        err = self.q_home - s.parts["joint_target"]
        a = np.zeros(spec.ACT_SIZE, np.float32)
        a[:7] = np.clip(err / spec.JOINT_DELTA, -1.0, 1.0)
        a[7] = 1.0                                             # open
        if np.abs(err).max() < 1e-3 and np.abs(s.parts["joint_vel"]).max() < 0.05:
            self.phase = "perceive"
        return Command(a)

    def _perceive(self, s: Sensors) -> Command:
        perc = P.perceive(self._rect(s, "birdseye"), self.cam)
        plan = self.planner.plan(perc)
        task = plan.task
        if task is not None and slot_rc(task.slot)[0] >= self.rows:
            task = None                                       # rows beyond this level
        if task is None:
            self.log.append(("finished", s.step, plan.filled, plan.blocked))
            return Command(np.zeros(spec.ACT_SIZE, np.float32), finished=True)
        r, c = slot_rc(task.slot)
        target = self._aim(task.slot, task.slot_pos, task.slot_yaw)
        self.task = dict(
            slot=task.slot, index=BUILD_ORDER.index(task.slot), target=target,
            slot_yaw=float(task.slot_yaw), cube=np.asarray(task.cube.pos, float), cube_yaw=float(task.cube.yaw),
            colour=task.cube.colour, held_steps=0, cube0=np.asarray(task.cube.pos, float).copy(),
            waypoints=MP.route(task.cube.pos, task.slot_pos)[[0, -1]],
            neighbours=np.array([c > 0, False, r > 0], np.float32), start=s.step, steps=0,
            prev=np.zeros(skill_spec.ACT_SIZE, np.float32), offset=None, hand_yaw0=None,
            mirror=bool(self.mirror and plan_stack_xy(perc)[1] < 0))
        sxy = plan_stack_xy(perc) * ([1.0, -1.0] if self.task["mirror"] else [1.0, 1.0])
        self.task["frame"] = skill_spec.frame_angle(sxy) if self.canonical_frame else 0.0
        self.log.append(("task", s.step, task.slot, task.cube.colour))
        self.task["path"] = None
        if self.use_map:
            # vision obstacle map -> transfer path (input for path-tracking skills; the video's 3D view)
            self._update_map(s, plan_stack_xy(perc))
            g, pl = MP.least_turn_yaws(self.task["cube_yaw"], self.task["slot_yaw"])
            try:
                self.task["path"] = MP.plan_transfer(self.task["cube"], self.task["target"], self.height_map, g, pl)
            except ValueError:
                pass
            self.log.append(("path", s.step, task.slot, self.task["path"] and self.task["path"].kind))
        self.goals = self._approach_goals(self.task["cube"], self.task["cube_yaw"], s.parts["joint_pos"]) \
            if self.use_approach else []
        if self.goals:
            self.phase, self.goal_steps = "approach", 0
            return self._approach(s)
        self.phase = "skill"
        return self._skill(s)

    def _approach_goals(self, cube, cube_yaw, q_now):
        """Straight lines of the hand: to above the cube at SAFE_Z (rotating to the grasp
        orientation), then down to APPROACH_H above it. The final configuration is the
        home-seeded IK solution (the training env's convention) when it is close."""
        rot = K.grasp_rotation(cube_yaw)
        z_t = self._transit_z(K.fk(q_now)[0], cube)
        above = np.array([cube[0], cube[1], z_t])
        low = np.array([cube[0], cube[1], cube[2] + self.APPROACH_H])
        rise = []
        ee_now = K.fk(q_now)[0]
        if z_t > MP.SAFE_Z and ee_now[2] < z_t - 0.01:
            # walls taller than the transit height on the way: straight up first (seed 309 L3:
            # the hand crossed a 0.41 m wall at 0.36 m)
            rise = K.cartesian_path(q_now, np.array([ee_now[0], ee_now[1], z_t]), K.fk(q_now)[1])
            if rise:
                q_now = rise[-1]
            self.log.append(("approach_high", round(z_t, 3)))
        leg1 = K.cartesian_path(q_now, above, rot)
        leg2 = K.cartesian_path(leg1[-1], low, rot) if leg1 else None
        q_ref, ep, er = K.ik(low, rot, K.HOME_Q)
        ref_ok = ep < 1e-3 and er < 1e-2
        if ref_ok and (not leg2 or np.abs(q_ref - leg2[-1]).max() >= 0.5):
            # the straight line ends in another IK branch than the training starts (far-side
            # cubes: joint 1 wrapped by ~1 rad and the skill stalls), so move in joint space at
            # transit height to the home-seeded configuration above the cube, then descend
            alt = self._joint_leg_above(q_now, above, rot)
            if alt is not None:
                leg1, leg2 = alt, K.cartesian_path(alt[-1], low, rot)
                self.log.append(("approach_rebranch",))
        if not leg1 or not leg2:
            self.log.append(("approach_ik_failed",))
            return []
        if ep < 1e-3 and er < 1e-2 and np.abs(q_ref - leg2[-1]).max() < 0.5:
            leg2[-1] = q_ref
        leg1 = rise + list(leg1)
        goals = [(q, 0.04, self.APPROACH_MAX) for q in leg1] + [(q, 0.03, self.APPROACH_SLOW) for q in leg2[:-1]]
        return goals + [(leg2[-1], 0.01, self.APPROACH_SLOW)]

    def _transit_z(self, start, cube):
        """Hand transit height for the approach: SAFE_Z, or above the tallest mapped obstacle near
        the straight line from `start` to above the cube (top + MARGIN_Z + HANG, at most Z_MAX)."""
        if self.height_map is None:
            return MP.SAFE_Z
        obs = MP.as_obstacles(self.height_map)
        a, b = np.asarray(start, float)[:2], np.asarray(cube, float)[:2]
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / MP.DS)) + 1)
        xy = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]
        top = float(MP._height_profile(xy, obs, MP.CLEAR_XY).max(initial=0.0))
        return float(np.clip(top + MP.MARGIN_Z + MP.HANG, MP.SAFE_Z, MP.Z_MAX))

    def _joint_leg_above(self, q_now, above, rot):
        """Joint-space path from q_now to the home-seeded IK solution at `above` (via the home
        pose when the direct blend would bring the hand below REBRANCH_MIN_Z). None if no IK."""
        q_above, ep, er = K.ik(above, rot, K.HOME_Q)
        if ep > 1e-3 or er > 1e-2:
            return None

        def blend(a, b):
            n = int(np.ceil(np.abs(b - a).max() / self.REBRANCH_STEP)) or 1
            return [a + (b - a) * (i / n) for i in range(1, n + 1)]
        direct = blend(np.asarray(q_now, float), q_above)
        if min(K.fk(q)[0][2] for q in direct) >= self.REBRANCH_MIN_Z:
            return direct
        via = blend(np.asarray(q_now, float), K.HOME_Q) + blend(K.HOME_Q, q_above)
        return via if min(K.fk(q)[0][2] for q in via) >= self.REBRANCH_MIN_Z else None

    def _depart_goals(self, q_now):
        """Straight up from the current hand pose to SAFE_Z, slowly, rotation kept. The skill may
        raise done with the fingers still beside the cube (seed 300: 2.5 cm above the slot); a
        joint-space move home from there swept the placed cube out of the wall."""
        p, rot = K.fk(q_now)
        if p[2] >= MP.SAFE_Z - 0.01:
            return []
        path = K.cartesian_path(q_now, np.array([p[0], p[1], MP.SAFE_Z]), rot, step=0.02)
        if not path:
            self.log.append(("depart_ik_failed",))
            return []
        # slow while the fingers can still touch the cube (first 5 cm), then at approach speed
        z = [K.fk(q)[0][2] for q in path]
        return [(q, 0.03, self.APPROACH_SLOW if zi < p[2] + 0.05 else self.APPROACH_MAX)
                for q, zi in zip(path[:-1], z)] + [(path[-1], 0.02, self.APPROACH_MAX)]

    def _depart(self, s: Sensors) -> Command:
        """Brake first: the skill can end with the hand moving fast beside the cube (seed 314:
        5-10 mm per step); the targets hold the arm where it is each step (pure damping, no
        return to an earlier pose), then the lift is planned from where it stopped."""
        if self.braking:
            q = s.parts["joint_pos"]
            a = np.zeros(spec.ACT_SIZE, np.float32)
            a[:7] = np.clip((K.hold_target(q) - s.parts["joint_target"]) / spec.JOINT_DELTA, -1.0, 1.0)
            a[7] = 1.0
            self.goal_steps += 1
            if np.abs(s.parts["joint_vel"]).max() < 0.05 or self.goal_steps >= self.BRAKE_STEPS:
                self.braking, self.goal_steps = False, 0
                self.goals = self._depart_goals(q)
                if not self.goals:
                    self.phase = "home"
            return Command(a)
        return self._follow(s, "home")

    def _approach(self, s: Sensors) -> Command:
        return self._follow(s, "skill")

    def _lift(self, s: Sensors) -> Command:
        return self._follow(s, "skill", grip=-1.0)

    def _lift_goals(self, t, p, cube):
        """Straight up to the planned path's top height, if the path crosses an obstacle and the
        skill has just taken the cube off the table (once per task); else []."""
        path = t.get("path")
        width = float(p["gripper"][0])
        if t.get("lift_checked") or path is None or not (0.016 < width < 0.0205) \
                or cube[2] < t["cube0"][2] + self.LIFT_TRIGGER:
            return []
        t["lift_checked"] = True
        pts = np.asarray(path.points)
        if (pts[:, 2] - np.asarray(path.clearance)).max() <= 0.01:      # nothing to clear
            return []
        q = np.asarray(p["joint_pos"], float)
        ee, rot = K.fk(q)
        z = float(pts[:, 2].max())
        if ee[2] >= z - 0.02:
            return []
        legs = K.cartesian_path(q, np.array([ee[0], ee[1], z]), rot, step=0.02)
        if not legs:
            self.log.append(("lift_ik_failed", t["steps"]))
            return []
        self.log.append(("lift", t["steps"], t["slot"], round(float(ee[2]), 3), round(z, 3)))
        return [(qq, 0.03, self.LIFT_SPEED) for qq in legs[:-1]] + [(legs[-1], 0.02, self.LIFT_SPEED)]

    def _follow(self, s: Sensors, then: str, grip: float = 1.0) -> Command:
        """Track self.goals (joint configurations) with the gripper open, then switch to `then`.
        The position targets walk (rate-limited) to the gravity hold of each goal
        (K.hold_target, as the training starts); steering by the measured angles integrates the
        error and overshoots once a skill has left the targets far ahead of the arm (seed 314:
        the depart dipped 6 cm back down and pushed the placed cube 11 mm off its slot)."""
        q_goal, tol, amax = self.goals[0]
        q, target = s.parts["joint_pos"], s.parts["joint_target"]
        err_t = K.hold_target(q_goal) - target
        a = np.zeros(spec.ACT_SIZE, np.float32)
        a[:7] = np.clip(err_t / spec.JOINT_DELTA, -amax, amax)
        a[7] = grip
        self.goal_steps += 1
        last = len(self.goals) == 1
        still = np.abs(s.parts["joint_vel"]).max() < 0.05
        # the arm itself within tol (bounds its lag behind the targets); the last goal also settled
        reached = np.abs(q_goal - q).max() < tol and (not last or still)
        if reached or self.goal_steps >= self.APPROACH_TIMEOUT:
            self.goals.pop(0)
            self.goal_steps = 0
            if not self.goals:
                self.phase = then
                if then == "skill" and grip < 0:
                    self.log.append(("lift_done", s.step, "reached" if reached else "timeout"))
                    self.task["prev"] = np.r_[np.zeros(7), -1.0].astype(np.float32)  # closed, holding
                elif then == "skill":
                    self.log.append(("handover", s.step, "reached" if reached else "timeout"))
                    self.task["prev"] = np.r_[np.zeros(7), 1.0].astype(np.float32)   # open, as mode 1
        return Command(a)

    def _cube_estimate(self, s: Sensors):
        """Cube estimate: perceived pose until grasped, then carried with the hand (robot readings),
        frozen again once the gripper opens."""
        t = self.task
        ee, rot = s.parts["ee_pos"], s.parts["ee_rot"].reshape(2, 3).T
        x, y = rot[:, 0], rot[:, 1]
        R = np.stack([x, y, np.cross(x, y)], 1)
        width = float(s.parts["gripper"][0])
        hand_yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        held = 0.016 < width < 0.0205
        if t["offset"] is None and held and np.linalg.norm(t["cube"] - ee) < 0.03:
            # clamped: centred between the pads along the closing axis (site y); along the pad
            # faces (site x) and the hand axis (site z) as at the grasp, within plausible bounds
            off = R.T @ (t["cube"] - ee)
            off = np.array([np.clip(off[0], -0.006, 0.006), 0.0, np.clip(off[2], -0.003, 0.010)])
            t["offset"], t["hand_yaw0"], t["yaw_at_grasp"] = off, hand_yaw, t["cube_yaw"]
        if t["offset"] is not None:
            if held:
                t["cube"] = ee + R @ t["offset"]
                t["cube_yaw"] = t["yaw_at_grasp"] + hand_yaw - t["hand_yaw0"]
                t["held_steps"] += 1
                near = np.linalg.norm(t["cube"] - t["target"]) < self.INHAND_NEAR
                if self.inhand_cameras and (near or t["held_steps"] % self.INHAND_EVERY == 1):
                    est, score = self._camera_estimate(s, t["cube"], hand_yaw, R[:2, 0], t["colour"])
                    if score > 0.2:
                        t["offset"] = R.T @ (est - ee)
                        t["cube"] = est
            elif width > 0.03:
                t["offset"] = None                            # released: estimate stays put
        return t["cube"], t["cube_yaw"]

    def _path_points(self, t) -> np.ndarray:
        """The task's planned transfer path, resampled (skill_spec.PATH_POINTS); without a plan
        (no map, or planning failed) the obstacle-free plan, as in training."""
        if "path_pts" not in t:
            path = t.get("path")
            if path is None:
                path = MP.plan_transfer(t["cube0"], t["target"])
            t["path_pts"] = skill_spec.resample_path(path.points)
        return t["path_pts"]

    def _arm_axes(self, p: dict):
        """skill_spec.arm_axes from the kit's own robot model at the encoder readings."""
        if self._fk is None:
            m = S.load_model()
            self._fk = (m, mujoco.MjData(m))
        m, d = self._fk
        d.qpos[:7], d.qvel[:7] = p["joint_pos"], p["joint_vel"]
        d.qpos[7:9] = p["gripper"][0]
        mujoco.mj_forward(m, d)
        return skill_spec.arm_axes(m, d)

    def _robot_masks(self, s: Sensors) -> dict:
        """Where the robot covers each corner image (see _robot_views)."""
        return self._robot_views(s, S.CORNER_CAMERAS)[0]

    def _robot_views(self, s: Sensors, cams, depth: bool = False):
        """({cam: mask}, {cam: depth}): where the robot covers each image and its depth along the
        camera axis there (inf elsewhere; only with depth=True), rendered from its own joint angles
        with every cube removed (the same self-model render a real setup makes)."""
        m = s._m
        if self._seg is None or self._seg[0] is not m:
            r = mujoco.Renderer(m, spec.IMG_H, spec.IMG_W)
            r.enable_segmentation_rendering()
            rd = mujoco.Renderer(m, spec.IMG_H, spec.IMG_W)
            rd.enable_depth_rendering()
            robot, _, _ = _geom_sets(m)
            self._seg = (m, r, rd, mujoco.MjData(m), np.flatnonzero(robot))
        _, r, rd, d_self, robot_ids = self._seg
        d_self.qpos[:] = s._d.qpos
        for c in S.CUBE_NAMES:
            S.set_cube_pose(m, d_self, c, [5.0, 5.0, -5.0])
        mujoco.mj_forward(m, d_self)
        masks, depths = {}, {}
        for c in cams:
            r.update_scene(d_self, camera=c)
            ids = r.render()
            masks[c] = (ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(ids[..., 0], robot_ids)
            if depth:
                rd.update_scene(d_self, camera=c)
                depths[c] = np.where(masks[c], rd.render(), np.inf)
        return masks, depths

    def _rect(self, s: Sensors, cam: str) -> np.ndarray:
        """Feed `cam` undistorted to the kit's pinhole camera (published K and dist only)."""
        cache = getattr(self, "_rect_cache", None)
        if cache is None or cache[0] is not s:
            cache = self._rect_cache = (s, {})
        if cam not in cache[1]:
            cache[1][cam] = self.map_cams[cam].undistort(s.image(cam))
        return cache[1][cam]

    def _update_map(self, s: Sensors, stack_xy) -> None:
        """Obstacle voxels from the five feeds at this perceive pose, intersected with the earlier
        ones (obstacles are static; the robot and the cubes, which hide parts of the scene, move)."""
        masks, depths = self._robot_views(s, spec.CAMERAS, depth=True)
        occ = P.obstacle_voxels({c: self._rect(s, c) for c in spec.CAMERAS}, self.map_cams, masks, depths, stack_xy)
        self.occ = occ if self.occ is None else P.grounded(self.occ & occ)
        self.height_map = P.height_map(self.occ)

    def _camera_estimate(self, s: Sensors, guess, hand_yaw, pad_xy, colour):
        imgs = {c: self._rect(s, c) for c in S.CORNER_CAMERAS}
        pad = np.asarray(pad_xy, float) / max(np.linalg.norm(pad_xy), 1e-9)
        return P.estimate_held_cube(imgs, self.corner_cams, self._robot_masks(s), colour,
                                    np.asarray(guess, float), hand_yaw, pad)

    def _skill(self, s: Sensors) -> Command:
        t = self.task
        cube, cube_yaw = self._cube_estimate(s)
        p = s.parts
        obs = skill_spec.build_obs(
            joint_pos=p["joint_pos"], joint_vel=p["joint_vel"], gripper=p["gripper"][:1],
            joint_target=p["joint_target"], prev_action=t["prev"], ee_pos=p["ee_pos"], ee_rot=p["ee_rot"],
            cube_pos=cube, cube_yaw=cube_yaw, target_pos=t["target"], target_yaw=t["slot_yaw"],
            neighbours=t["neighbours"], waypoints=t["waypoints"],
            skill_time=t["steps"] / skill_spec.SKILL_TIMEOUT_STEPS, cubes_left=(9 - t["index"]) / 9.0,
            path=self._path_points(t), arm_axes=self._arm_axes(p))
        if t.get("mirror", False):
            obs = skill_spec.mirror_obs(obs)
        if t["frame"] != 0.0:
            obs = skill_spec.canonicalize(obs, t["frame"])
        feed = {"obs": obs[None, :self.obs_size]}               # older networks: the first OBS_SIZE_V01/V02
        if "images" in self.net.inputs:
            feed["images"] = s.images[None]                    # all five feeds (spec.CAMERAS)
        out = self.net.run(feed)
        a = np.clip(np.asarray(out["action"], np.float32).ravel(), -1, 1)
        if t.get("mirror", False):
            a = skill_spec.mirror_action(a)                    # back to the real scene
        done, give_up = skill_spec.decode_flags(out["flags"])
        give_up = give_up and self.use_give_up
        done = done and self.use_done
        if self.wrist_align:
            a7 = self._align(t, cube, p)
            if a7 is not None:
                a[6] = a7
        if self.release_gate and a[7] > 0.0 and self._gate(t, cube, float(p["gripper"][0])):
            a[7] = -1.0                                        # keep the fingers closed
        if self.kit_lift:
            goals = self._lift_goals(t, p, cube)
            if goals:
                t["prev"], t["steps"] = a, t["steps"] + 1
                self.goals, self.goal_steps, self.phase = goals, 0, "lift"
                return self._lift(s)
        t["prev"], t["steps"] = a, t["steps"] + 1
        width = float(p["gripper"][0])
        if 0.016 < width < 0.0205 and np.linalg.norm(cube - t["target"]) < self.RELEASE_NEAR:
            t["near_held"] = True
        t["open_steps"] = t.get("open_steps", 0) + 1 if (t.get("near_held") and width > self.RELEASE_OPEN) else 0
        released = t["open_steps"] >= self.RELEASE_STEPS
        if give_up:
            self.planner.give_up(t["cube"])
        ending = done or give_up or released or t["steps"] >= skill_spec.SKILL_TIMEOUT_STEPS
        if ending and not (give_up or released) and np.linalg.norm(t["cube"] - t["cube0"]) < self.STUCK_MOVE:
            # the cube never left its spot: retry it up to stuck_retries times (the approach starts
            # afresh from the perceive pose), then skip it
            n = self._stuck_attempts(t["cube0"]) + 1
            if n > getattr(self, "stuck_retries", 0):
                self.planner.give_up(t["cube0"])
                self.log.append(("skip_cube", s.step, t["slot"]))
            else:
                self.log.append(("retry_cube", s.step, t["slot"], n))
        if ending:
            why = "give_up" if give_up else "done" if done else "released" if released else "timeout"
            self.log.append(("skill_end", s.step, t["slot"], why))
            self.goals, self.goal_steps = [], 0
            self.braking, self.phase = True, "depart"
            self.net.reset()
        return Command(a)

    def _aim(self, slot: str, slot_pos, slot_yaw: float) -> np.ndarray:
        """Where the skill is sent for `slot`: the slot centre, with the columns aimed apart by
        row_spread (column c at (c - 1) * row_spread along the row) so that a cube landing a little
        towards its neighbour sits beside it instead of on its edge."""
        target = np.asarray(slot_pos, float).copy()
        spread = getattr(self, "row_spread", 0.0)
        if spread:
            c = slot_rc(slot)[1]
            target[:2] += (c - 1) * spread * np.array([-np.sin(slot_yaw), np.cos(slot_yaw)])
        return target

    def _stuck_attempts(self, cube_xy) -> int:
        """Times the cube at cube_xy has ended a skill without moving (counted, returns before)."""
        xy = np.asarray(cube_xy, float)[:2]
        lst = getattr(self, "stuck_count", None)
        if lst is None:
            lst = self.stuck_count = []
        for i, (p, k) in enumerate(lst):
            if np.linalg.norm(p - xy) < 0.025:
                lst[i] = (p, k + 1)
                return k
        lst.append((xy.copy(), 1))
        return 0

    @staticmethod
    def closing_axis_error(q, slot_yaw: float) -> tuple[float, float]:
        """(angle of the finger closing axis (site y) from the stacking-area x axis, wrapped to
        +-90 deg; its derivative with respect to joint 7), from the kit's kinematic model."""
        def ang(qq):
            y = K.fk(qq)[1][:, 1]
            return (np.arctan2(y[1], y[0]) - slot_yaw + np.pi / 2) % np.pi - np.pi / 2
        q = np.asarray(q, float)
        e = ang(q)
        dq = np.zeros(7); dq[6] = 1e-3
        de = (ang(q + dq) - e + np.pi / 2) % np.pi - np.pi / 2
        return float(e), float(de / 1e-3)

    def _align(self, t, cube, p):
        """Joint 7 action that turns the fingers across the row, or None outside the zone."""
        width = float(p["gripper"][0])
        # held, or letting go after being held at the slot (the skill twisted the wrist by up to
        # 15 deg while opening): aligned until the kit counts the release
        held = 0.016 < width < 0.0205 or (t.get("near_held", False) and width >= 0.0205)
        over = np.linalg.norm(cube[:2] - t["target"][:2]) < self.RELEASE_NEAR
        low = cube[2] - t["target"][2] < self.ALIGN_Z
        if not (held and over and low):
            return None
        if cube[2] - t["target"][2] < self.ALIGN_HOLD_Z:
            return 0.0                                     # hold the joint 7 target
        e, de = self.closing_axis_error(p["joint_pos"], t["slot_yaw"])
        if abs(de) < 0.3:                                  # hand not pointing down: leave it
            return None
        if not t.get("aligning"):
            t["aligning"] = True
            self.log.append(("align", t["steps"], t["slot"], round(float(np.rad2deg(e)), 1)))
        dq7 = -self.ALIGN_GAIN * e / de
        # position target follows the arm (no wind-up): target = q7 + dq7
        dq7 = dq7 + (p["joint_pos"][6] - p["joint_target"][6])
        return float(np.clip(dq7 / spec.JOINT_DELTA, -self.ALIGN_MAX, self.ALIGN_MAX))

    def _gate(self, t, cube, width) -> bool:
        """Called when the skill commands the fingers wider than the cube (a[7] > 0: per-finger
        command > GRIPPER_OPEN / 2 = 20 mm): True while the held cube is over the slot but still
        above it, for GATE_MAX such steps at most."""
        held = 0.016 < width < 0.0205
        over = np.linalg.norm(cube[:2] - t["target"][:2]) < self.RELEASE_NEAR
        high = cube[2] - t["target"][2] > self.GATE_Z
        if not (held and over and high) or t.get("gate_steps", 0) >= self.GATE_MAX:
            return False
        if t.get("gate_steps", 0) == 0:
            self.log.append(("gate", t["steps"], t["slot"], round(float(cube[2] - t["target"][2]), 4)))
        t["gate_steps"] = t.get("gate_steps", 0) + 1
        return True

    def act(self, s: Sensors) -> Command:
        return {"home": self._home, "perceive": self._perceive, "approach": self._approach,
                "skill": self._skill, "depart": self._depart, "lift": self._lift}[self.phase](s)


# -------------------------------------------------------------------------------------- runner
@dataclass
class EpisodeResult:
    seed: int
    level: int
    steps: int                       # control steps until finished (or the limit)
    finished: bool                   # the policy said finished before the limit
    placement: float                 # filled slots / level slots (stillness-gated)
    compactness: float               # stillness-gated
    still: bool
    efficiency: float                # J, sum |tau * qvel| dt over arm joints
    smoothness: float                # mean squared L2 norm of action differences
    safety: dict = field(default_factory=dict)
    penalty: float = 0.0
    filled: list = field(default_factory=list)

    @property
    def n_placed(self) -> int:
        return len(self.filled)


# Arm parts checked against obstacles (organiser decision 9 Dec): links 5-7, hand, fingers.
CONTACT_BODIES = ("link5", "link6", "link7", "hand", "left_finger", "right_finger")
_CHECK_BIT = 8          # collision bit used only in the checking copy of the model


class ObstacleCheck:
    """Arm-obstacle overlap, checked geometrically (obstacles collide only with cubes in the
    physics, so the arm passes through them; the scene's design note says the scorer checks it).
    A copy of the model in which every geom of CONTACT_BODIES and every obstacle geom get a bit of
    their own; each control step the robot's joint angles are copied into it and MuJoCo's
    collision pass runs (no dynamics). overlap() is True if any of those pairs touch or overlap."""

    def __init__(self, scene: ES.EpisodeScene):
        # the bits are set before compiling: MuJoCo builds a mesh's collision hull only for geoms
        # that can collide (the arm's visual meshes have none in the physics model)
        def edit(spec):
            arm_bodies = {spec.body(n).name for n in CONTACT_BODIES}
            for g in spec.geoms:
                g.contype, g.conaffinity, g.margin = 0, 0, 0.0
                if (g.name or "").startswith("obst_"):
                    g.conaffinity = _CHECK_BIT
            for n in arm_bodies:
                for g in spec.body(n).geoms:
                    g.contype = _CHECK_BIT
        m, d = ES.build(scene, edit=edit)
        bodies = {m.body(n).id for n in CONTACT_BODIES}
        arm = np.isin(m.geom_bodyid, list(bodies))
        obst = np.array([(m.geom(i).name or "").startswith("obst_") for i in range(m.ngeom)])
        self.m, self.d, self.arm, self.obst = m, d, arm, obst
        self.active = bool(obst.any())

    def overlap(self, qpos: np.ndarray) -> bool:
        if not self.active:
            return False
        self.d.qpos[:9] = qpos[:9]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        return any(self.d.contact[i].dist <= 0.0 for i in range(self.d.ncon))


def _geom_sets(m):
    robot_bodies = {m.body(n).id for n in ("hand", "left_finger", "right_finger")} | {
        i for i in range(m.nbody) if m.body(i).name.startswith("link")}
    robot = np.isin(m.geom_bodyid, list(robot_bodies))
    obst = np.array([(m.geom(i).name or "").startswith("obst_") for i in range(m.ngeom)])
    table = m.geom("table").id
    return robot, obst, table


def run_episode(scene: ES.EpisodeScene, policy, max_steps: int = spec.EPISODE_TIMEOUT_STEPS,
                recorder=None) -> EpisodeResult:
    m, d = ES.build(scene)
    m.opt.timestep = spec.SIM_DT
    n_sub = int(round(spec.CTRL_DT / spec.SIM_DT))
    renderer = L.FeedRenderer(m)          # the five feeds through their lenses (lens.py)
    rows = ES.LEVEL_ROWS[scene.level]
    policy.reset(rows)
    robot, obst, table = _geom_sets(m)
    obstacle_check = ObstacleCheck(scene)
    force = np.zeros(6)
    prev = np.zeros(spec.ACT_SIZE, np.float32)
    energy, smooth, finished, steps = 0.0, 0.0, False, 0
    safety = {k: 0 for k in SAFETY_POINTS}
    for t in range(max_steps):
        cmd = policy.act(Sensors(m, d, renderer, t, prev, rows))
        a = np.clip(np.asarray(cmd.action, np.float32).ravel(), -1.0, 1.0)
        if not np.all(np.isfinite(a)):
            a = np.zeros(spec.ACT_SIZE, np.float32)
        if t > 0:
            smooth += float(np.sum((a - prev) ** 2))
        target, grip = spec.decode_action(a, d.ctrl[:7])
        d.ctrl[:7], d.ctrl[7] = target, grip
        for _ in range(n_sub):
            mujoco.mj_step(m, d)
            energy += float(np.sum(np.abs(d.actuator_force[:7] * d.qvel[:7]))) * spec.SIM_DT
            if recorder is not None:
                recorder.on_step(d)
        # safety, once per control step
        hit_obst = obstacle_check.overlap(d.qpos)
        hit_table = False
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if robot[g1] != robot[g2]:
                other = g2 if robot[g1] else g1
                if other == table:
                    mujoco.mj_contactForce(m, d, i, force)
                    hit_table |= force[0] > TABLE_FORCE_LIMIT
        safety["obstacle_contact_steps"] += int(hit_obst)
        safety["table_force_steps"] += int(hit_table)
        q = d.qpos[:7]
        safety["joint_limit_steps"] += int(((q < spec.JOINT_LOW + JOINT_LIMIT_MARGIN)
                                            | (q > spec.JOINT_HIGH - JOINT_LIMIT_MARGIN)).any())
        prev, steps = a, t + 1
        if cmd.finished:
            finished = True
            break
    # settle: hold the targets, gripper unchanged
    start = {n: S.cube_pos(m, d, n) for n in S.CUBE_NAMES}
    max_move = {n: 0.0 for n in S.CUBE_NAMES}
    for _ in range(int(round(SETTLE_S / spec.SIM_DT))):
        mujoco.mj_step(m, d)
        if recorder is not None:
            recorder.on_step(d)
        for n in S.CUBE_NAMES:
            max_move[n] = max(max_move[n], float(np.linalg.norm(S.cube_pos(m, d, n) - start[n])))
    yaw = S.slot_yaw(d)
    slots = {s: (S.slot_colour(s), d.site(s).xpos.copy()) for s in scene.slots}
    cubes = [(n.split("_")[1], S.cube_pos(m, d, n), S.cube_quat(m, d, n)) for n in S.CUBE_NAMES]
    pl = M.match_slots(slots, yaw, cubes)
    wall = [S.CUBE_NAMES[i] for i in pl.filled.values()]
    still = all(max_move[n] <= STILL_MOVE and S.cube_speed(m, d, n)[0] <= STILL_SPEED for n in wall)
    n_slots = len(scene.slots)
    placement = len(pl.filled) / n_slots if still else 0.0
    placed = [(cubes[i][1], cubes[i][2]) for i in pl.filled.values()]
    ideal = [slots[s][1] for s in pl.filled]
    comp = M.compactness(placed, ideal, d.site("stack_area").xpos.copy(), yaw) * M.N_SLOTS / n_slots \
        if (still and placed) else 0.0
    off = sum(1 for n in S.CUBE_NAMES if S.cube_pos(m, d, n)[2] < -0.01)
    safety["cubes_off_table"] = off
    # counts are non-negative event counts measured by the runner (never from the policy); the
    # penalty is clamped at >= 0 so no input can turn it into a bonus
    safety = {k: max(0, int(v)) for k, v in safety.items()}
    penalty = max(0.0, float(sum(SAFETY_POINTS[k] * v for k, v in safety.items())))
    renderer.close()
    return EpisodeResult(scene.seed, scene.level, steps, finished, placement, min(1.0, comp), still,
                         energy, smooth / max(1, steps - 1), safety, penalty,
                         sorted(pl.filled) if still else [])
