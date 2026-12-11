"""Single-cube skill training environment (MJX, playground MjxEnv API).

One episode = one skill: the arm starts in the `perceive` pose, the cubes lie on the table at a
random layout (ranges.yaml), the slots earlier in the build order are already filled, and the
policy must bring the task planner's cube to the next slot and report done.

  observation  spec.OBS_FIELDS (identical layout to spec.build_obs; tested)
  action       spec.ACT_SIZE + 2 values in [-1, 1]: the skill action, then the flags
               [done, give_up], raised above flag_threshold (exported as logits a - threshold)

Layouts are pre-sampled in numpy (layouts.sample_cubes) into a bank, with the task planner's
cube-to-slot assignment for a perfectly built wall, so reset is a table lookup.
v1: no obstacles (L1/L2 skill). Obstacles + give-up training come with the L3 generator.
v0.2 (7 Dec): a planned transfer path per (layout, task) around virtual walls (make_paths) is in
the observation (path_ahead, path_progress); carrying is rewarded along the path (track, path
potential), plus pick-up / release events, an early-drop penalty and an efficiency term.
"""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src.mjx_env import State

from raise26_challenge import layouts as L
from raise26_challenge import scene as S
from raise26_challenge import skill_spec as spec
from raise26_challenge.task_planner import BUILD_ORDER

SAFE_Z = 0.36     # route transfer height of the gripper site (as the scripted reference)
CLEAR_Z = 0.04       # hand (gripper site) height above the slot that counts as clear after release
PRE_PLACE = 0.06  # the cube passes this far above its slot before descending
PICKUP_Z = 0.03   # m above its table height: the cube counts as picked up
PATH_LATERAL = 2.0
WALL_HALF_THICK = 0.008     # m, training walls (16 mm, like obstacles.THICK)
WALL_PARTS = 3              # parts per training obstacle (T, U: 2-3 boxes)
# per part: centre x, centre y, half length, half thickness, angle, top height at -half, at +half
WALL_PARAMS = 7
# spheres checked against the training wall (obstacle terms): body name -> radius (m); the active
# cube is checked too (OBSTACLE_CUBE_R, half its diagonal)
OBSTACLE_BODIES = {"hand": 0.05, "left_finger": 0.015, "right_finger": 0.015, "link7": 0.05,
                   "link6": 0.06, "link5": 0.06, "link4": 0.06}
OBSTACLE_CUBE_R = 0.028   # weight of the distance off the path in the carry potential


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=spec.CTRL_DT,
        sim_dt=spec.SIM_DT,
        episode_length=spec.SKILL_TIMEOUT_STEPS,
        action_repeat=1,
        impl="jax",
        bank_size=4096,
        bank_seed=10_000,          # practice/training seeds; hidden seeds live in private/
        max_row=0,                 # 0: bottom row only (L1); 2: full wall
        arm_noise=0.05,            # rad, uniform, on the perceive pose
        # start-state curriculum: P(perceive pose), P(hand 6 cm above the cube, aligned),
        # P(hand around the cube, fingers closed), P(cube held PRE_PLACE above its slot),
        # P(cube just released in its slot, gripper open: teaches the final lift).
        # P(cube held on the way to its slot, at transit height: teaches the carry),
        # P(arm part-way from the perceive pose to 6 cm above the cube, joint-space blend: a
        # curriculum out of the perceive pose). The runner always starts from perceive. Shorter
        # tuples never draw the later starts.
        start_probs=(0.3, 0.15, 0.2, 0.2, 0.15, 0.0, 0.0),
        wall_gap=(0.0005, 0.002),  # outward spread per column of the pre-built wall (m)
        reward=config_dict.create(
            reach=1.0, grasp=0.5, lift=1.0, stage=3.0, carry=4.0, place=4.0, release=4.0, clear=2.0,
            # potential-based progress (reward per metre of distance closed this step)
            reach_progress=50.0, carry_progress=100.0,
            retreat=4.0,           # after releasing in the slot: hand height toward the clear height
            disturb=-1000.0, action_rate=-0.02, time=-0.1,   # disturb: per metre a wall cube moved beyond 1 mm
            done_success=100.0, done_fail=-5.0, give_up=-20.0, drop=-50.0,
            # on success the episode ends and pays this per remaining step, so finishing always
            # beats hovering just below the clear height (dense reward there ~21 per step; must stay above)
            success_fill=30.0,
            # path following while carrying (before the pre-place point): carry/carry_progress use
            # the path potential (arc length left + PATH_LATERAL x distance off the path) instead of
            # the straight-line distance to the pre-place point; track rewards staying on the path
            track=4.0, track_lin=-20.0,
            # one-off events: first pick-up (grasped and lifted PICKUP_Z), release in the slot, and
            # losing the cube before the pre-place point
            pickup=20.0, release_event=20.0, drop_early=-30.0,
            efficiency=-0.02,      # per joule of |torque x joint speed| (the scored efficiency)
            off_path=-50.0,        # leaving the path corridor (path_corridor > 0) ends the episode
            obstacle=-5.0, obstacle_depth=-200.0,   # per step touching the training wall; per metre into it
            hint=0.0,              # x sum of squares (arm action - path_dq) while path_dq is on
            # release precision (9 Dec; kit L1 misses: cubes let go 15-39 deg turned, 12-51 mm up,
            # or knocked after letting go). 0 = off (earlier runs).
            place_yaw=0.0,         # (1 - tanh(yaw error / 3 deg)) after the pre-place point, cube held
            bad_release=0.0,       # once: the fingers open past the cube after the pre-place point, not in the slot
            knock=0.0,             # per metre the cube moved since it was let go in the slot, per step
        ),
        end_on_success=True,
        held_variants=32,          # held-start poses per slot (variant 0 = nominal pre-place pose)
        # IK seeds for the held and near-cube starts: uniform offsets up to this (rad) on joints
        # 1/3/5/7, so the starts cover several arm configurations for the same hand pose (the
        # policy placed only from the one configuration the IK chain found; the demo and the
        # policy's own approach reach the pre-place point in others, ~0.7 rad away on joints 1/3)
        null_spread=1.0,
        prev_action_noise=0.5,
        # Wall (stacking-area) poses: 1 = the default pose only. K > 1: K poses from ranges.yaml
        # stack_area.random (pose 0 = default); each training env gets one (env i -> i mod K) via
        # wall_randomization(); reset() reads its pose from the model it runs on.
        wall_poses=1,
        wall_seed=77,
        wall_side=0,                 # 0 both sides of the robot; +1 / -1 only that side
        # share of training envs kept at the default pose (pose 0) so a policy fine-tuned from a
        # single-pose run keeps earning placement reward while it learns the others; 0 = env j
        # gets pose j mod K (tries 26-27c: placement reward vanished and the policy forgot)
        wall_default_frac=0.0,
        # Held-cube observation error, modelling the kit's corner-camera estimate (measured ~2 mm
        # per axis, refreshed every few steps, cube shifting in the grip in between): while the
        # cube is grasped, cube_pos = true + bias + e, e ~ N(0, held_obs_noise) per axis, redrawn
        # every held_obs_every steps. 0 = off (earlier runs).
        held_obs_noise=0.0,
        held_obs_every=5,     # held/near-cube starts: random previous arm action (+-, per joint)
        # Observations in the wall-bearing frame: every position, rotation and yaw is rotated
        # about the robot base (z) by -theta, joint 1 (pos/target) shifted by -theta, where theta
        # = bearing of the wall's bottom row minus that of the default pose. The arm and the table
        # are symmetric about the base axis and actions are joint deltas, so a moved wall looks
        # like the default bearing and only distance and relative yaw remain to generalise.
        canonical_frame=False,
        mirror=False,                # walls at -y run as their mirror image (skill_spec.mirror_obs)
        success_pos=0.004, success_yaw=np.deg2rad(5.0),
        flag_threshold=0.5,        # flag raised when its action > 0.5; export: logit = a - 0.5
        train_give_up=False,       # v1 has no unreachable cubes: give_up is ignored
        # Planned transfer paths (skill_spec 0.2): per (layout, task) a plan_transfer path from the
        # cube to PRE_PLACE above its slot, around virtual walls drawn between them (not physical:
        # the skill learns to follow any planned path). path_walls: P(no wall), P(low wall, the
        # path arches over), P(tall wall, the path goes around). Cached under path_cache.
        path_walls=(0.2, 0.45, 0.35),
        # 7 entries (try 66, user 10 Dec: obstacle variety like L3): P(none), P(low straight wall),
        # P(low V-notched wall), P(tall straight wall), P(T section), P(U section), P(L section);
        # each obstacle has up to WALL_PARTS parts with sloped tops (_virtual_obstacle). 3 entries:
        # the earlier single straight wall (_virtual_wall), unchanged.
        # processes for the bank precomputation (layouts, starts, paths); 1 = sequential, as in
        # earlier runs (identical results); > 1 splits by layout / wall pose (different RNG streams)
        bank_workers=1,
        # corridor: while carrying (before the pre-place point), a gripper farther than this from
        # the planned path ends the episode (reward off_path); 0 = off. Tighten as training goes.
        path_corridor=0.0,
        path_seed=5,
        path_cache="~/.cache/raise26/paths",
        # obs = {"state": spec obs, "privileged_state": spec obs + true state} for an asymmetric
        # actor-critic: only the critic (training only) sees the true state; the policy and the
        # ONNX export use "state" alone
        privileged_critic=True,
    )


def yaw_of_mat(mat):
    return jp.arctan2(mat[..., 1, 0], mat[..., 0, 0])


def yaw_err4(a, b):
    """Angle between yaws modulo 90 deg."""
    d = 4.0 * (a - b)
    return jp.abs(jp.arctan2(jp.sin(d), jp.cos(d))) / 4.0


def wall_pose_table(k: int, seed: int, side: int = 0) -> np.ndarray:
    """[k, 3] wall poses (x, y, yaw): row 0 the default pose, the rest from ranges.yaml
    stack_area.random (either side of the robot). side +1 / -1: only that side of the robot (row 0
    is then the default pose mirrored to that side)."""
    r = L.RANGES["stack_area"]
    x0, y0 = r["pos"]
    y0 = abs(y0) * side if side else y0
    out = [np.array([x0, y0, r.get("yaw", 0.0)], float)]
    rng = np.random.default_rng(seed)
    for _ in range(k - 1):
        side_k = 1.0 if rng.random() < 0.5 else -1.0
        side_k = float(side) if side else side_k
        out.append(np.array([rng.uniform(*r["random"]["x"]), side_k * rng.uniform(*r["random"]["abs_y"]),
                             rng.uniform(*r["random"]["yaw"])]))
    return np.array(out)


def _keepout(yaw: float, base) -> list[float]:
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return [c * base[0] + s * base[1], s * base[0] + c * base[1]]


def make_bank(n: int, seed0: int, slot_xy: np.ndarray, walls: np.ndarray | None = None,
              start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Cube poses [n, 9, 4] (x, y, z, yaw) in CUBE_NAMES order, and for each slot in build order
    the index of the cube the task planner assigns to it (nearest unused cube of its colour).
    With `walls` [K, 3], layout i belongs to wall pose i % K (slot_xy then [K, 9, 2]) and its cubes
    keep out of that wall."""
    poses = np.zeros((n, 9, 4), np.float32)
    assign = np.zeros((n, 9), np.int32)
    for i in range(n):
        gi = start + i                      # global layout index (chunks of a parallel build)
        if walls is None:
            lay, sxy = L.sample_cubes(seed0 + gi), slot_xy
        else:
            w = walls[gi % len(walls)]
            lay = L.sample_cubes(seed0 + gi, stack_xy=w[:2],
                                 keepout=_keepout(w[2], L.RANGES["cubes"]["stack_area_keepout"]))
            sxy = slot_xy[gi % len(walls)]
        slot_xy_i = sxy
        for j, name in enumerate(S.CUBE_NAMES):
            p, yaw = lay.cubes[name]
            poses[i, j] = (*p, yaw)
        used = set()
        for k, slot in enumerate(BUILD_ORDER):
            row = int(slot[6])
            cands = [j for j in range(3 * row, 3 * row + 3) if j not in used]
            j = min(cands, key=lambda j: np.linalg.norm(poses[i, j, :2] - slot_xy_i[k]))
            used.add(j)
            assign[i, k] = j
    return poses, assign


def solve_ik(m, d, site, pos, rot, q0, iters=150, damping=1e-3):
    """Damped least-squares IK for the 7 arm joints (position + orientation of `site`)."""
    q = q0.copy()
    jp_, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        cur = d.site_xmat[site].reshape(3, 3)
        e_p = pos - d.site_xpos[site]
        e_r = 0.5 * sum(np.cross(cur[:, i], rot[:, i]) for i in range(3))
        if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
            break
        mujoco.mj_jacSite(m, d, jp_, jr, site)
        J = np.vstack([jp_[:, :7], jr[:, :7]])
        e = np.concatenate([e_p, e_r])
        q = q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
        q = np.clip(q, spec.JOINT_LOW, spec.JOINT_HIGH)
    return q, float(np.linalg.norm(e_p))


NULL_JOINTS = np.array([0, 2, 4, 6])   # joints 1/3/5/7: offsets here move the arm along its
                                       # redundant direction rather than the hand


class SpreadIK:
    """IK whose solutions are spread over the arm's redundant (null-space) direction: the seed
    is the reference solution plus uniform offsets on joints 1/3/5/7; a solution is kept only if
    it reaches the pose, stays within 1.5 x spread of the reference on every joint and the arm
    touches nothing static (table, platform, frame). Falls back to the reference solution."""

    def __init__(self, m, spread, rng, tries=8):
        self.m, self.spread, self.rng, self.tries = m, spread, rng, tries
        self.d = mujoco.MjData(m)
        robot = {m.body(n).id for n in ("hand", "left_finger", "right_finger")} | {
            i for i in range(m.nbody) if m.body(i).name.startswith("link")}
        cubes = {m.body(c).id for c in S.CUBE_NAMES}
        self._robot = np.isin(m.geom_bodyid, list(robot))
        self._cube = np.isin(m.geom_bodyid, list(cubes))
        self.kept = self.tried = 0

    def _ok(self, site, q, pos, rot):
        d = self.d
        d.qpos[:7], d.qpos[7:9] = q, 0.02
        mujoco.mj_forward(self.m, d)
        cur = d.site_xmat[site].reshape(3, 3)
        e_r = 0.5 * sum(np.cross(cur[:, i], rot[:, i]) for i in range(3))
        if np.linalg.norm(pos - d.site_xpos[site]) > 5e-4 or np.linalg.norm(e_r) > 5e-3:
            return False
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if self._robot[g1] != self._robot[g2] and not (self._cube[g1] or self._cube[g2]):
                return False
        return True

    def __call__(self, m, d, site, pos, rot, q_ref):
        if self.spread <= 0:
            return q_ref
        for _ in range(self.tries):
            self.tried += 1
            seed = q_ref.astype(float).copy()
            seed[NULL_JOINTS] += self.rng.uniform(-self.spread, self.spread, len(NULL_JOINTS))
            seed = np.clip(seed, spec.JOINT_LOW, spec.JOINT_HIGH)
            q, _ = solve_ik(m, d, site, pos, rot, seed, iters=300)
            # stay near the reference branch: the IK can wander from the seed into a flipped arm
            # (joint 1 turned ~2.5 rad, reaching over the back) that also reaches the pose
            if np.max(np.abs(q - q_ref)) > 1.5 * self.spread:
                continue
            if self._ok(site, q, pos, rot):
                self.kept += 1
                return q
        return q_ref


def vertical(r):
    """Closest rotation to r whose z axis points straight down (the home pose's gripper is
    tilted ~7.5 deg, which would make a held cube land on an edge)."""
    x = np.array([r[0, 0], r[1, 0], 0.0])
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], 1)


def hold_ctrl(m, q):
    """Arm position targets that hold configuration q at rest: the position actuators sag by
    gravity_torque / kp (~4 cm at the hand), so the target is q + gravity_torque / kp."""
    d = mujoco.MjData(m)
    d.qpos[:7] = q
    d.qpos[7:9] = 0.02
    mujoco.mj_forward(m, d)
    kp = m.actuator_gainprm[:7, 0]
    return (np.asarray(q, float) + d.qfrc_bias[:7] / kp).astype(np.float32)


def grasp_starts(m, poses, assign, n_tasks, heights=(0.06, 0.008), spread=0.0, seed=1):
    """Arm configurations with the gripper site `h` above each task's cube centre, pointing down,
    fingers square to the cube (yaw chosen mod 90 deg nearest the home wrist). [n, n_tasks, H, 7]
    With spread > 0 the first height's configuration is spread over the null space (SpreadIK);
    the lower heights follow from it."""
    d = mujoco.MjData(m)
    sik = SpreadIK(m, spread, np.random.default_rng(seed))
    S.reset_home(m, d, "home")
    site = m.site("gripper").id
    r_home = vertical(d.site_xmat[site].reshape(3, 3))
    yaw_home = np.arctan2(r_home[1, 0], r_home[0, 0])
    q_home = d.qpos[:7].copy()
    out = np.zeros((len(poses), n_tasks, len(heights), 7), np.float32)
    for i in range(len(poses)):
        for k in range(n_tasks):
            x, y, z, yaw = poses[i, assign[i, k]]
            dyaw = (yaw - yaw_home + np.pi / 4) % (np.pi / 2) - np.pi / 4
            c, s_ = np.cos(dyaw), np.sin(dyaw)
            rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ r_home
            q = q_home
            for h_i, h in enumerate(heights):
                pos = np.array([x, y, z + h])
                q, _ = solve_ik(m, d, site, pos, rot, q)
                if h_i == 0:
                    q = sik(m, d, site, pos, rot, q)
                out[i, k, h_i] = q
    return out


def carry_starts(m, slot_pos, slot_yaw, n_tasks):
    """Arm configurations holding a cube PRE_PLACE above each slot, fingers closing along the
    stacking-area x axis (required with touching neighbours). [n_tasks, 7]"""
    d = mujoco.MjData(m)
    S.reset_home(m, d, "home")
    site = m.site("gripper").id
    r_home = vertical(d.site_xmat[site].reshape(3, 3))
    axis = d.body("left_finger").xpos - d.body("right_finger").xpos
    phi = np.arctan2(axis[1], axis[0])
    dyaw = (slot_yaw - phi + np.pi / 2) % np.pi - np.pi / 2
    c, s_ = np.cos(dyaw), np.sin(dyaw)
    rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ r_home
    out = np.zeros((n_tasks, 7), np.float32)
    release = np.zeros((n_tasks, 7), np.float32)   # same hand pose with the cube in its slot
    cube = np.zeros((n_tasks, 7), np.float32)      # held cube pose: centred between the pads,
    pads = [m.geom("left_finger_pad").id, m.geom("right_finger_pad").id]   # square to the hand
    for k in range(n_tasks):
        out[k], _ = solve_ik(m, d, site, slot_pos[k] + np.array([0, 0, PRE_PLACE + 0.008]), rot,
                             d.qpos[:7].copy() if k == 0 else out[k - 1].astype(float))
        d.qpos[:7], d.qpos[7:9] = out[k], 0.02
        mujoco.mj_kinematics(m, d)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.site_xmat[site])
        centre = 0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]])
        cube[k] = (*centre, *q)
        release[k], _ = solve_ik(m, d, site, slot_pos[k] + np.array([0, 0, 0.008 + 0.003]), rot,
                                 out[k].astype(float))
    return out, cube, release


def held_variants(m, slot_pos, slot_yaw, n_tasks, n_var, seed=0, in_hand=(0.004, 0.002),
                  spread=0.0):
    """Held-cube start poses around each slot's pre-place point: variant 0 is the nominal pose,
    the others shift the hand up to +-2 cm in x/y, raise it up to 3 cm and turn the wrist up to
    +-4 deg, and shift the cube in the hand by up to +-in_hand[0] along the pad faces and
    +-in_hand[1] vertically (a real grasp from a noisy cube estimate is not centred: the IK demo's
    grasps are off by ~2.7 mm std along the pads). With spread > 0, variants > 0 hold the hand
    pose in arm configurations spread over the null space (SpreadIK).
    Returns q, ctrl, cube [n_tasks, n_var, 7]."""
    rng = np.random.default_rng(seed)
    sik = SpreadIK(m, spread, np.random.default_rng(seed + 1))
    d = mujoco.MjData(m)
    S.reset_home(m, d, "home")
    site = m.site("gripper").id
    r_home = vertical(d.site_xmat[site].reshape(3, 3))
    axis = d.body("left_finger").xpos - d.body("right_finger").xpos
    phi = np.arctan2(axis[1], axis[0])
    base = (slot_yaw - phi + np.pi / 2) % np.pi - np.pi / 2
    pads = [m.geom("left_finger_pad").id, m.geom("right_finger_pad").id]
    q_out = np.zeros((n_tasks, n_var, 7), np.float32)
    c_out = np.zeros((n_tasks, n_var, 7), np.float32)
    cube = np.zeros((n_tasks, n_var, 7), np.float32)
    q_prev = d.qpos[:7].copy()
    for k in range(n_tasks):
        for v in range(n_var):
            off = np.zeros(3) if v == 0 else np.r_[rng.uniform(-0.02, 0.02, 2), rng.uniform(0, 0.03)]
            dyaw = base + (0.0 if v == 0 else np.deg2rad(rng.uniform(-4, 4)))
            c, s_ = np.cos(dyaw), np.sin(dyaw)
            rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ r_home
            pos = slot_pos[k] + np.array([0, 0, PRE_PLACE + 0.008]) + off
            q, _ = solve_ik(m, d, site, pos, rot, q_prev.astype(float))
            if v > 0:
                q = sik(m, d, site, pos, rot, q)
            q_out[k, v], c_out[k, v] = q, hold_ctrl(m, q)
            d.qpos[:7], d.qpos[7:9] = q, 0.02
            mujoco.mj_kinematics(m, d)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[site])
            centre = 0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]])
            if v > 0:
                close = d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]]
                face = np.cross([0.0, 0.0, 1.0], close)
                face /= np.linalg.norm(face)
                centre = centre + face * rng.uniform(-in_hand[0], in_hand[0]) \
                    + np.array([0, 0, rng.uniform(-in_hand[1], in_hand[1])])
            cube[k, v] = (*centre, *quat)
            if v == 0:
                q_prev = q
    return q_out, c_out, cube


def transit_starts(m, poses, assign, slot_pos, slot_yaw, n_tasks, spread=0.0, seed=2,
                   in_hand=(0.004, 0.002)):
    """Cube held on the way from its table pose to its slot: the hand at a random fraction 0.1-0.9
    of the way (+-2 cm sideways), between the carry height (10 cm above the slot) and SAFE_Z, its
    yaw blended from the grasp yaw to the place yaw like the demo's carry; arm configurations
    spread over the null space (SpreadIK); cube offset in the hand as held_variants.
    Returns q, ctrl, cube [n, n_tasks, 7]."""
    rng = np.random.default_rng(seed)
    sik = SpreadIK(m, spread, np.random.default_rng(seed + 1))
    d = mujoco.MjData(m)
    S.reset_home(m, d, "home")
    site = m.site("gripper").id
    r_home = vertical(d.site_xmat[site].reshape(3, 3))
    yaw_home = np.arctan2(r_home[1, 0], r_home[0, 0])
    axis = d.body("left_finger").xpos - d.body("right_finger").xpos
    phi = np.arctan2(axis[1], axis[0])
    per_layout = np.ndim(slot_pos) == 3          # [n, tasks, 3] and slot_yaw [n]
    pads = [m.geom("left_finger_pad").id, m.geom("right_finger_pad").id]
    q_home = d.qpos[:7].copy()
    shape = (len(poses), n_tasks, 7)
    q_out, c_out, cube = (np.zeros(shape, np.float32) for _ in range(3))
    for i in range(len(poses)):
        for k in range(n_tasks):
            x, y, z, yaw = poses[i, assign[i, k]]
            y_grasp = (yaw - yaw_home + np.pi / 4) % (np.pi / 2) - np.pi / 4
            f = rng.uniform(0.1, 0.9)
            sp = slot_pos[i][k] if per_layout else slot_pos[k]
            sy = slot_yaw[i] if per_layout else slot_yaw
            y_place = (sy - phi + np.pi / 2) % np.pi - np.pi / 2
            xy = (1 - f) * np.array([x, y]) + f * sp[:2]
            along = sp[:2] - np.array([x, y])
            side = np.array([-along[1], along[0]]) / (np.linalg.norm(along) + 1e-9)
            xy = xy + side * rng.uniform(-0.02, 0.02)
            pos = np.r_[xy, rng.uniform(sp[2] + 0.10, SAFE_Z)]
            dyaw = (1 - f) * y_grasp + f * y_place + np.deg2rad(rng.uniform(-4, 4))
            c, s_ = np.cos(dyaw), np.sin(dyaw)
            rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ r_home
            q, _ = solve_ik(m, d, site, pos, rot, q_home.astype(float))
            q = sik(m, d, site, pos, rot, q)
            q_out[i, k], c_out[i, k] = q, hold_ctrl(m, q)
            d.qpos[:7], d.qpos[7:9] = q, 0.02
            mujoco.mj_kinematics(m, d)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[site])
            close = d.geom_xpos[pads[0]] - d.geom_xpos[pads[1]]
            face = np.cross([0.0, 0.0, 1.0], close)
            face /= np.linalg.norm(face)
            centre = 0.5 * (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]]) \
                + face * rng.uniform(-in_hand[0], in_hand[0]) \
                + np.array([0, 0, rng.uniform(-in_hand[1], in_hand[1])])
            cube[i, k] = (*centre, *quat)
    return q_out, c_out, cube


def _virtual_wall(rng, a, b, kind):
    """A wall across the a -> b line in the table plane, or None: (motion_planner.Block, params)
    with params = (centre x, centre y, half length, half thickness, angle, height)."""
    from raise26_challenge import motion_planner as MP
    d = b[:2] - a[:2]
    L = float(np.linalg.norm(d))
    if kind == 0 or L < 0.30:
        return None
    u = d / L
    c = a[:2] + rng.uniform(0.35, 0.65) * d + rng.normal(0, 0.03) * np.array([-u[1], u[0]])
    ang = np.arctan2(u[1], u[0]) + np.pi / 2 + rng.uniform(-0.5, 0.5)
    half = (rng.uniform(0.075, 0.175) if kind == 1 else rng.uniform(0.06, 0.125))
    h = rng.uniform(0.06, 0.30) if kind == 1 else rng.uniform(0.50, 0.60)
    e = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-e[1], e[0]]) * WALL_HALF_THICK
    quad = np.array([c - half * e - n, c + half * e - n, c + half * e + n, c - half * e + n])
    clear = (MP.CLEAR_XY if kind == 1 else MP.TALL_CLEAR_XY) + 0.02   # tall: the route goes around it
    if min(MP._quad_dist(a[:2], quad), MP._quad_dist(b[:2], quad)) < clear:
        return None
    return MP.Block(quad, np.full(4, h)), np.array([c[0], c[1], half, WALL_HALF_THICK, ang, h])


def _part(c, ang, half, h0, h1):
    """A straight wall part: (motion_planner.Block, params [WALL_PARAMS]); its top slopes
    linearly from h0 at -half to h1 at +half along its length."""
    from raise26_challenge import motion_planner as MP
    e = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-e[1], e[0]]) * WALL_HALF_THICK
    quad = np.array([c - half * e - n, c + half * e - n, c + half * e + n, c - half * e + n])
    return MP.Block(quad, np.array([h0, h1, h1, h0])), np.array([c[0], c[1], half, WALL_HALF_THICK, ang, h0, h1])


def _virtual_obstacle(rng, a, b, kind, tries=6):
    """An obstacle across the a -> b line, or None: (blocks, params [WALL_PARTS, WALL_PARAMS]).
    kind 1 low straight, 2 low V-notched (two parts sloping down to the notch), 3 tall straight,
    4 T, 5 U, 6 L section (parts low or, with P 0.3, tall). Window holes are not modelled: the
    kit's planner never threads them, so a windowed wall acts as a solid one here. Parts keep
    the planner's clearance from the cube and the slot."""
    from raise26_challenge import motion_planner as MP
    d = b[:2] - a[:2]
    L = float(np.linalg.norm(d))
    if kind == 0 or L < 0.30:
        return None
    u = d / L
    for _ in range(tries):
        c = a[:2] + rng.uniform(0.35, 0.65) * d + rng.normal(0, 0.03) * np.array([-u[1], u[0]])
        ang = np.arctan2(u[1], u[0]) + np.pi / 2 + rng.uniform(-0.5, 0.5)   # across the line
        e = np.array([np.cos(ang), np.sin(ang)])
        nrm = np.array([-e[1], e[0]])
        tall = kind == 3 or (kind >= 4 and rng.random() < 0.3)
        h = rng.uniform(0.40, 0.60) if tall else rng.uniform(0.05, 0.35)
        parts = []
        if kind == 1:
            parts.append(_part(c, ang, rng.uniform(0.075, 0.175), h, h))
        elif kind == 2:
            half = rng.uniform(0.08, 0.18)
            h_out = rng.uniform(0.12, 0.35)
            h_in = rng.uniform(0.03, h_out - 0.06)
            parts.append(_part(c - 0.5 * half * e, ang, 0.5 * half, h_out, h_in))
            parts.append(_part(c + 0.5 * half * e, ang, 0.5 * half, h_in, h_out))
        elif kind == 3:
            parts.append(_part(c, ang, rng.uniform(0.06, 0.125), h, h))
        else:
            half_b = rng.uniform(0.07, 0.14)
            half_a = rng.uniform(0.04, 0.09)
            side = rng.choice([-1.0, 1.0])
            parts.append(_part(c, ang, half_b, h, h))                              # bar across
            arm_ang = ang + np.pi / 2
            if kind == 4:                                                          # T: stem at the centre
                parts.append(_part(c + side * (half_a + WALL_HALF_THICK) * nrm, arm_ang, half_a, h, h))
            ends = (-1.0, 1.0) if kind == 5 else (rng.choice([-1.0, 1.0]),)       # U: both ends, L: one
            if kind in (5, 6):
                for en in ends:
                    parts.append(_part(c + en * half_b * e + side * (half_a + WALL_HALF_THICK) * nrm,
                                       arm_ang, half_a, h, h))
        clear = (MP.TALL_CLEAR_XY if tall else MP.CLEAR_XY) + 0.02
        if min(min(MP._quad_dist(a[:2], blk.quad), MP._quad_dist(b[:2], blk.quad)) for blk, _ in parts) < clear:
            continue
        params = np.zeros((WALL_PARTS, WALL_PARAMS))
        for j, (_, prm) in enumerate(parts):
            params[j] = prm
        return [blk for blk, _ in parts], params
    return None


def _as_parts(wl):
    """Old single-wall params [..., 6] -> [..., WALL_PARTS, WALL_PARAMS] (flat top, one part)."""
    out = np.zeros(wl.shape[:-1] + (WALL_PARTS, WALL_PARAMS), np.float32)
    out[..., 0, :5] = wl[..., :5]
    out[..., 0, 5] = out[..., 0, 6] = wl[..., 5]
    return out


def _paths_chunk(args):
    poses, assign, slot_pos, n_tasks, walls, seed = args
    return make_paths(poses, assign, slot_pos, n_tasks, walls, seed, cache=None, workers=1)


def make_paths(poses, assign, slot_pos, n_tasks, walls=(0.3, 0.45, 0.25), seed=5, cache=None, workers=1):
    """(paths, walls): resampled planned transfer paths [N, n_tasks, PATH_POINTS, 3] (float32) for
    bank layout i, task t, from its cube (poses[i, assign[i, t]]) to PRE_PLACE above
    slot_pos[i, t], around a wall drawn across the line per (i, t) (_virtual_wall), and those walls
    [N, n_tasks, 6] (centre x, y, half length, half thickness, angle, height; height 0 = none).
    The walls are not in the MuJoCo model: the reward checks the arm and the cube against them
    (obstacle terms). Cached as .npz keyed by the inputs."""
    import hashlib
    from pathlib import Path
    from raise26_challenge import motion_planner as MP
    key = hashlib.sha1(np.ascontiguousarray(poses).tobytes() + np.ascontiguousarray(assign).tobytes()
                       + np.ascontiguousarray(slot_pos[:, :n_tasks]).tobytes()
                       + repr((n_tasks, tuple(walls), seed, spec.PATH_POINTS, spec.SPEC_VERSION,
                               *(("parallel", workers) if workers > 1 else ()),
                               "walls", MP.CLEAR_XY, MP.TALL_CLEAR_XY, MP.HANG, MP.MARGIN_Z)).encode()).hexdigest()[:16]
    f = Path(cache).expanduser() / f"paths_{key}.npz" if cache else None
    if f is not None and f.exists():
        z = np.load(f)
        w = z["walls"]
        return z["paths"], (_as_parts(w) if w.ndim == 3 else w)
    if workers > 1 and len(poses) > workers:
        import multiprocessing as mpr
        idx = np.array_split(np.arange(len(poses)), workers)
        jobs = [(poses[ix], assign[ix], slot_pos[ix], n_tasks, walls, seed * 1000 + j) for j, ix in enumerate(idx)]
        with mpr.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_paths_chunk, jobs)
        out = np.concatenate([p for p, _ in parts])
        wl = np.concatenate([w for _, w in parts])
    else:
        rng = np.random.default_rng(seed)
        out = np.zeros((len(poses), n_tasks, spec.PATH_POINTS, 3), np.float32)
        wl = np.zeros((len(poses), n_tasks, WALL_PARTS, WALL_PARAMS), np.float32)
        multi = len(walls) == 7
        for i in range(len(poses)):
            for t in range(n_tasks):
                a = np.asarray(poses[i, assign[i, t], :3], float)
                b = np.asarray(slot_pos[i, t], float)
                if multi:
                    obst = _virtual_obstacle(rng, a, b, rng.choice(7, p=walls))
                    blocks, prm = obst if obst is not None else ([], None)
                else:
                    wall = _virtual_wall(rng, a, b, rng.choice(3, p=walls))
                    blocks = [wall[0]] if wall is not None else []
                    prm = _as_parts(wall[1][None])[0] if wall is not None else None
                try:
                    tp = MP.plan_transfer(a, b, blocks)
                    if prm is not None:
                        wl[i, t] = prm
                except ValueError:
                    tp = MP.plan_transfer(a, b)
                out[i, t] = spec.resample_path(tp.points)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, paths=out, walls=wl)
    return out, wl


def wall_penetration(points, radii, wall, xp=np):
    """Sum over spheres (points [P, 3], radii [P]) and wall parts of how deep each sphere reaches
    into a part (params from make_paths, [WALL_PARTS, WALL_PARAMS]: standing on the table, top
    sloping from h0 at -half to h1 at +half; a part with both heights 0 is absent). Old
    single-wall params [6] are accepted (flat top)."""
    if wall.shape[-1] == 6 and wall.ndim == 1:
        wall = xp.concatenate([wall[:5], wall[5:6], wall[5:6]])[None]
    total = 0.0
    for j in range(wall.shape[0]):
        cx, cy, half, thick, ang, h0, h1 = (wall[j, k] for k in range(7))
        c, s = xp.cos(ang), xp.sin(ang)
        dx, dy = points[:, 0] - cx, points[:, 1] - cy
        lx = c * dx + s * dy
        t = xp.clip((lx + half) / xp.maximum(2 * half, 1e-6), 0.0, 1.0)
        h = h0 + (h1 - h0) * t
        q = xp.stack([xp.abs(lx) - half, xp.abs(-s * dx + c * dy) - thick, points[:, 2] - h], -1)
        outside = xp.linalg.norm(xp.maximum(q, 0.0), axis=-1)
        inside = xp.minimum(xp.max(q, axis=-1), 0.0)
        pen = xp.maximum(radii - (outside + inside), 0.0)
        total = total + xp.sum(pen) * (xp.maximum(h0, h1) > 0)
    return total


# -- parallel bank precomputation (config.bank_workers > 1): each worker loads its own model
def _pool_map(fn, jobs, workers):
    import multiprocessing as mpr
    with mpr.get_context("spawn").Pool(workers) as pool:
        return pool.map(fn, jobs)


def _bank_chunk(args):
    n, seed0, start, slot_xy, walls = args
    return make_bank(n, seed0, slot_xy, walls, start=start)


def _grasp_chunk(args):
    poses, assign, n_tasks, spread, seed = args
    return grasp_starts(S.load_model(), poses, assign, n_tasks, spread=spread, seed=seed)


def _transit_chunk(args):
    poses, assign, slot_pos, slot_yaw, n_tasks, spread, seed = args
    return transit_starts(S.load_model(), poses, assign, slot_pos, slot_yaw, n_tasks, spread=spread, seed=seed)


def _pose_chunk(args):
    """Slots, carry and held starts for wall poses `walls` (rows of wall_pose_table)."""
    walls, n_tasks, n_var, spread = args
    m = S.load_model()
    d = mujoco.MjData(m)
    sb = m.body("stack_area").id
    z0 = m.body_pos[sb][2]
    out = []
    for w in walls:
        m.body_pos[sb] = [w[0], w[1], z0]
        m.body_quat[sb] = S.yaw_quat(float(w[2]))
        mujoco.mj_kinematics(m, d)
        slots = S.slot_positions(m, d)
        sp = np.array([slots[x] for x in BUILD_ORDER], np.float32)
        sy = float(S.slot_yaw(d))
        out.append((sp, sy, carry_starts(m, sp, sy, n_tasks),
                    held_variants(m, sp, sy, n_tasks, n_var, spread=spread)))
    return out


class SingleCubeSkill(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict | None = None, config_overrides=None):
        super().__init__(config or default_config(), config_overrides)
        m = S.load_model()
        m.opt.timestep = self.sim_dt
        self._mj_model = m
        self._mjx_model = mjx.put_model(m, impl=self._config.impl)
        d = mujoco.MjData(m)
        S.reset_home(m, d, "perceive")
        self._init_q = d.qpos.copy()
        self._init_ctrl = d.ctrl.copy()
        self._gripper_site = m.site("gripper").id
        self._arm_jnt = np.array([m.joint(j).id for j in spec.ARM_JOINTS])
        self._kp = np.asarray(m.actuator_gainprm[:7, 0], np.float32)
        self._obst_body = np.array([m.body(b).id for b in OBSTACLE_BODIES])
        self._obst_r = np.array(list(OBSTACLE_BODIES.values()) + [OBSTACLE_CUBE_R], np.float32)
        self._cube_qadr = np.array([S.cube_qpos_adr(m, c) for c in S.CUBE_NAMES])
        self._cube_vadr = np.array([S.cube_qvel_adr(m, c) for c in S.CUBE_NAMES])
        self._cube_body = np.array([m.body(c).id for c in S.CUBE_NAMES])
        self._slot_col = np.array([int(s[9]) for s in BUILD_ORDER])
        self._n_tasks = 3 * (int(self._config.max_row) + 1)
        # wall poses: per pose k, slots [K, 9, 3] and yaw [K]; the model is moved for each pose
        # while its starts are computed, then put back to the default pose
        self._stack_body = m.body("stack_area").id
        K = max(1, int(self._config.wall_poses))
        self._walls = wall_pose_table(K, int(self._config.wall_seed), int(self._config.get("wall_side", 0))).astype(np.float32)
        pos0, quat0 = m.body_pos[self._stack_body].copy(), m.body_quat[self._stack_body].copy()
        slot_pos, slot_yaw, carry, held = [], [], [], []
        W = int(self._config.get("bank_workers", 1))
        if W > 1 and K > 1:
            chunks = np.array_split(self._walls, min(W, K))
            for res in _pool_map(_pose_chunk, [(c, self._n_tasks, self._config.held_variants,
                                                 self._config.null_spread) for c in chunks], min(W, K)):
                for sp, sy, ca, he in res:
                    slot_pos.append(sp); slot_yaw.append(sy); carry.append(ca); held.append(he)
        for k in (range(K) if not (W > 1 and K > 1) else ()):
            m.body_pos[self._stack_body] = [*self._walls[k, :2], pos0[2]]
            m.body_quat[self._stack_body] = S.yaw_quat(float(self._walls[k, 2]))
            mujoco.mj_kinematics(m, d)
            slots = S.slot_positions(m, d)
            slot_pos.append(np.array([slots[s] for s in BUILD_ORDER], np.float32))
            slot_yaw.append(float(S.slot_yaw(d)))
            carry.append(carry_starts(m, slot_pos[k], slot_yaw[k], self._n_tasks))
            # varied held starts (RL learned to place only from the exact nominal pose)
            held.append(held_variants(m, slot_pos[k], slot_yaw[k], self._n_tasks,
                                      self._config.held_variants, spread=self._config.null_spread))
        m.body_pos[self._stack_body], m.body_quat[self._stack_body] = pos0, quat0
        mujoco.mj_kinematics(m, d)
        self._slot_pos = np.stack(slot_pos)                       # [K, 9, 3]
        self._slot_yaw = np.array(slot_yaw, np.float32)           # [K]
        self._wall_xy = self._walls[:, :2]
        p0 = self._slot_pos[0, :3].mean(0)            # default pose: bottom row centre
        self._bearing0 = float(np.arctan2(p0[1], p0[0]))
        self._q_carry, self._carry_cube, self._q_release = (np.stack(x) for x in zip(*carry))
        self._qh, self._ch, self._cubeh = (np.stack(x) for x in zip(*held))   # [K, tasks, var, 7]
        N = int(self._config.bank_size)
        if W > 1:
            idx = np.array_split(np.arange(N), W)
            res = _pool_map(_bank_chunk, [(len(ix), self._config.bank_seed, int(ix[0]),
                                           self._slot_pos[:, :, :2] if K > 1 else self._slot_pos[0, :, :2],
                                           self._walls if K > 1 else None) for ix in idx], W)
            self._poses = np.concatenate([r[0] for r in res]); self._assign = np.concatenate([r[1] for r in res])
        elif K > 1:
            self._poses, self._assign = make_bank(self._config.bank_size, self._config.bank_seed,
                                                  self._slot_pos[:, :, :2], self._walls)
        else:   # identical to the single-pose bank of earlier runs
            self._poses, self._assign = make_bank(self._config.bank_size, self._config.bank_seed,
                                                  self._slot_pos[0, :, :2])
        self._layout_pose = np.arange(self._config.bank_size) % K
        if W > 1:
            self._q_starts = np.concatenate(_pool_map(_grasp_chunk, [
                (self._poses[ix], self._assign[ix], self._n_tasks, self._config.null_spread, 1 + 1000 * j)
                for j, ix in enumerate(idx)], W))
        else:
            self._q_starts = grasp_starts(m, self._poses, self._assign, self._n_tasks,
                                          spread=self._config.null_spread)
        self._c_release = np.apply_along_axis(lambda q: hold_ctrl(m, q), -1, self._q_release)
        # matching position targets so the start poses do not sag (perceive keeps its keyframe ctrl)
        self._c_starts = np.apply_along_axis(lambda q: hold_ctrl(m, q), -1, self._q_starts)
        self._c_carry = np.apply_along_axis(lambda q: hold_ctrl(m, q), -1, self._q_carry)
        # mode 6: joint-space blend perceive -> above the cube, fraction 0.1-0.95 per (layout, task)
        f = np.random.default_rng(3).uniform(0.1, 0.95, self._q_starts.shape[:2] + (1,))
        self._qb = ((1 - f) * self._init_q[:7] + f * self._q_starts[:, :, 0]).astype(np.float32)
        self._cb = np.apply_along_axis(lambda q: hold_ctrl(m, q), -1, self._qb)
        if W > 1:
            sp_l, sy_l = self._slot_pos[self._layout_pose], self._slot_yaw[self._layout_pose]
            res = _pool_map(_transit_chunk, [(self._poses[ix], self._assign[ix], sp_l[ix], sy_l[ix], self._n_tasks,
                                              self._config.null_spread, 2 + 1000 * j) for j, ix in enumerate(idx)], W)
            self._qt, self._ct, self._cubet = (np.concatenate([r[k] for r in res]) for k in range(3))
        else:
            self._qt, self._ct, self._cubet = transit_starts(
                m, self._poses, self._assign, self._slot_pos[self._layout_pose],
                self._slot_yaw[self._layout_pose], self._n_tasks, spread=self._config.null_spread)
        self._paths, self._path_walls = make_paths(self._poses, self._assign, self._slot_pos[self._layout_pose],
                                 self._n_tasks, tuple(self._config.path_walls), int(self._config.path_seed),
                                 self._config.path_cache, workers=W)
        # neighbours (-y filled, +y filled, below filled) of slot k when slots < k are filled
        nb = np.zeros((9, 3), np.float32)
        for k, s in enumerate(BUILD_ORDER):
            r, c = int(s[6]), int(s[9])
            nb[k] = (c > 0, False, r > 0)   # row-major build: left and below are always done
        self._neighbours = nb

    # ------------------------------------------------------------------ properties
    @property
    def xml_path(self) -> str:
        return str(S.TRICOLOUR_XML)

    @property
    def action_size(self) -> int:
        return spec.ACT_SIZE + 2

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def wall_randomization(self, sys: mjx.Model, rng: jax.Array):
        """Brax/Playground randomization_fn: env j gets wall pose j mod K (stack_area body pose).
        Returns (batched model, in_axes)."""
        n = rng.shape[0]
        K = len(self._walls)
        j = jp.arange(n)
        f = float(self._config.wall_default_frac)
        if f > 0 and K > 1:
            # first round(f*n) envs at pose 0, the rest cycle through poses 1..K-1
            n0 = int(round(f * n))
            k = jp.where(j < n0, 0, 1 + (j - n0) % (K - 1))
        else:
            k = j % K
        w = jp.asarray(self._walls)[k]
        b = self._stack_body
        pos = jp.repeat(sys.body_pos[None], n, 0).at[:, b, :2].set(w[:, :2])
        quat = jp.repeat(sys.body_quat[None], n, 0).at[:, b].set(
            jp.stack([jp.cos(w[:, 2] / 2), jp.zeros(n), jp.zeros(n), jp.sin(w[:, 2] / 2)], -1))
        in_axes = jax.tree_util.tree_map(lambda x: None, sys).tree_replace({"body_pos": 0, "body_quat": 0})
        return sys.tree_replace({"body_pos": pos, "body_quat": quat}), in_axes

    def batched(self, n: int, seed: int = 0):
        """(reset, step) over n envs, env j on its own wall pose (wall_randomization): jitted
        reset(keys [n]) -> State and step(State, actions [n, A]) -> State. For rollouts outside
        brax's trainer (imitation, critic warm-up, evaluation)."""
        sys_v, axes = self.wall_randomization(self.mjx_model, jax.random.split(jax.random.PRNGKey(seed), n))

        def with_model(f):
            def g(model, *a):
                old = self._mjx_model
                self._mjx_model = model
                try:
                    return f(*a)
                finally:
                    self._mjx_model = old
            return g
        reset = jax.jit(jax.vmap(with_model(self.reset), in_axes=(axes, 0)))
        step = jax.jit(jax.vmap(with_model(self.step), in_axes=(axes, 0, 0)))
        return (lambda keys: reset(sys_v, keys)), (lambda st, a: step(sys_v, st, a))

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array) -> State:
        cfg = self._config
        rng, k_lay, k_task, k_arm, k_gap, k_wall, k_noise, k_mode, k_rel = jax.random.split(rng, 9)
        k_prev = jax.random.fold_in(k_rel, 2)
        # this env's wall pose: read from the model it runs on (wall_randomization), nearest entry
        K = len(self._walls)
        sxy = self._mjx_model.body_pos[self._stack_body][:2]
        kp = jp.argmin(jp.sum((jp.asarray(self._wall_xy) - sxy) ** 2, -1))
        i = kp + K * jax.random.randint(k_lay, (), 0, cfg.bank_size // K)
        slot_pos, slot_yaw = jp.asarray(self._slot_pos)[kp], jp.asarray(self._slot_yaw)[kp]
        task = jax.random.randint(k_task, (), 0, self._n_tasks)
        poses = jp.asarray(self._poses)[i]                     # [9, 4]
        assign = jp.asarray(self._assign)[i]                   # [9]
        # pre-built wall: slots before `task` hold their assigned cubes, columns spread outward
        gap = jax.random.uniform(k_gap, (), minval=cfg.wall_gap[0], maxval=cfg.wall_gap[1])
        col = jp.asarray(self._slot_col)
        wn = jax.random.uniform(k_wall, (9, 2), minval=-1.0, maxval=1.0)
        ex = jp.array([jp.cos(slot_yaw), jp.sin(slot_yaw), 0.0])      # stack-frame x, y
        ey = jp.array([-jp.sin(slot_yaw), jp.cos(slot_yaw), 0.0])
        wall = (slot_pos + ((col - 1) * gap)[:, None] * ey + (wn[:, 0] * 5e-4)[:, None] * ex
                + jp.array([0.0, 0.0, 2e-4]))
        wall_yaw = slot_yaw + wn[:, 1] * np.deg2rad(0.5)
        built = jp.arange(9) < task
        cube_pos = poses[:, :3].at[assign].set(
            jp.where(built[:, None], wall, poses[assign, :3]))
        cube_yaw = poses[:, 3].at[assign].set(jp.where(built, wall_yaw, poses[assign, 3]))
        active = assign[task]
        mode = jax.random.choice(k_mode, len(cfg.start_probs), p=jp.asarray(cfg.start_probs))
        table_pos, table_yaw = cube_pos[active], cube_yaw[active]   # what perception saw
        hv = jax.random.randint(jax.random.fold_in(k_rel, 1), (), 0, self._config.held_variants)
        held = jp.asarray(self._cubeh)[kp, task, hv]
        transit = jp.asarray(self._cubet)[i, task]
        # mode 4: just released in the slot (within tolerance), gripper open around it
        released = slot_pos[task] + jp.concatenate(
            [jax.random.uniform(k_rel, (2,), minval=-0.0015, maxval=0.0015), jp.array([2e-4])])
        cube_pos = cube_pos.at[active].set(
            jp.where(mode == 3, held[:3], jp.where(mode == 4, released,
                                                   jp.where(mode == 5, transit[:3], table_pos))))
        cube_yaw = cube_yaw.at[active].set(jp.where(mode >= 3, slot_yaw, table_yaw))
        q_starts = jp.concatenate([jp.asarray(self._init_q[None, :7], jp.float32),
                                   jp.asarray(self._q_starts)[i, task],          # above, around
                                   jp.asarray(self._qh)[kp, task, hv][None],     # held at slot
                                   jp.asarray(self._q_release)[kp, task][None],  # released
                                   jp.asarray(self._qt)[i, task][None],          # in transit
                                   jp.asarray(self._qb)[i, task][None]])         # part-way
        arm = q_starts[mode]
        c_starts = jp.concatenate([jp.asarray(self._init_ctrl[None, :7], jp.float32),
                                   jp.asarray(self._c_starts)[i, task],
                                   jp.asarray(self._ch)[kp, task, hv][None],
                                   jp.asarray(self._c_release)[kp, task][None],
                                   jp.asarray(self._ct)[i, task][None],
                                   jp.asarray(self._cb)[i, task][None]])
        noise_scale = jp.where(mode == 0, cfg.arm_noise, 0.0)
        arm = arm + jax.random.uniform(k_arm, (7,), minval=-1.0, maxval=1.0) * noise_scale
        closed = (mode == 2) | (mode == 3) | (mode == 5)
        # in the air (mode 3) the fingers start 0.5 mm inside the cube so the grip holds from the
        # first step; on the table (mode 2) they start just touching
        fingers = jp.where((mode == 3) | (mode == 5), 0.0195, jp.where(mode == 2, 0.0201, spec.GRIPPER_OPEN))
        qpos = jp.asarray(self._init_q).at[:7].set(arm).at[7:9].set(fingers)
        quat = jp.stack([jp.cos(cube_yaw / 2), jp.zeros(9), jp.zeros(9), jp.sin(cube_yaw / 2)], -1)
        quat = quat.at[active].set(jp.where(mode == 3, held[3:],
                                            jp.where(mode == 5, transit[3:], quat[active])))
        for j in range(9):
            a = int(self._cube_qadr[j])
            qpos = qpos.at[a:a + 3].set(cube_pos[j]).at[a + 3:a + 7].set(quat[j])
        arm_ctrl = jp.where(mode == 0, qpos[:7], c_starts[mode])
        ctrl = jp.asarray(self._init_ctrl).at[:7].set(arm_ctrl).at[7].set(
            jp.where(closed, 0.0, spec.GRIPPER_OPEN))
        data = mjx_env.make_data(self._mj_model, qpos=qpos, qvel=jp.zeros(self._mjx_model.nv),
                                 ctrl=ctrl, impl=self._mjx_model.impl.value)
        data = mjx.forward(self._mjx_model, data)
        # kit-level estimates, fixed for the skill (perception noise)
        n = jax.random.normal(k_noise, (7,))
        noise = spec.PERCEPTION_NOISE
        target = slot_pos[task]
        # mirror: a wall at -y is shown to the policy as its mirror image (y -> -y)
        sc = slot_pos[:3].mean(0)
        mirror = ((sc[1] < 0) & cfg.mirror).astype(jp.float32)
        bearing = self._bearing(sc) * (1.0 - 2.0 * mirror)
        frame = bearing - self._bearing0 if cfg.canonical_frame else jp.array(0.0)
        info = {
            "rng": rng,
            "task": task,
            "active": active,
            "slot_yaw": slot_yaw,
            # perception estimate of the cube on the table (route waypoint) and the per-episode
            # estimate bias; during the skill the kit tracks the cube (also in hand) with the
            # corner cameras, modelled as true pose + this bias
            "cube_est": table_pos + n[0:3] * noise["pos"],
            "cube_yaw_est": table_yaw + n[3] * noise["yaw"],
            "cube_bias": jp.concatenate([n[0:3] * noise["pos"], n[3:4] * noise["yaw"]]),
            "target": target,
            "target_est": target + n[4:7] * noise["target_pos"],
            "frame": frame,
            "mirror": mirror,
            "wall_start": cube_pos,
            # per CUBE (CUBE_NAMES order): 1 for cubes already in the wall. `built` above is per
            # SLOT (build order); the assignment maps slot k -> cube assign[k].
            "built": jp.zeros(9).at[assign].set(built.astype(jp.float32)),
            # near-cube/held starts: random previous arm action and the gripper command that
            # matches the fingers (a hand-off arrives with a history, not with zeros)
            "prev_action": jp.where(
                ((mode >= 1) & (mode <= 3)) | (mode >= 5),
                jp.concatenate([jax.random.uniform(k_prev, (7,), minval=-1.0, maxval=1.0)
                                * cfg.prev_action_noise,
                                jp.where(closed, -1.0, 1.0)[None]]),
                jp.zeros(spec.ACT_SIZE)),
            "pre_reached": (mode == 4).astype(jp.float32),
            # latched once the cube has been let go inside its slot: after that, grabbing it again
            # earns nothing (policies learned to re-grasp the placed cube and lift it back out)
            "released": (mode == 4).astype(jp.float32),
            "grasped_once": jp.array(0.0),
            "cube_z0": table_pos[2],
            # distances at the previous step for the progress terms (stage 0: gripper->cube,
            # 1: cube->pre-place point, 2: cube->slot)
            "d_prev": jp.linalg.norm(data.xpos[self._cube_body][active]
                                     - data.site_xpos[self._gripper_site]),
            "stage_prev": jp.array(0.0),
            "steps": jp.array(0.0),
            "held_err": jp.zeros(3),
            "path": jp.asarray(self._paths)[i, task],              # planned transfer path (gripper site)
            "wall": jp.asarray(self._path_walls)[i, task],          # the wall it goes over / around
            "picked": (mode >= 3).astype(jp.float32),            # pick-up bonus paid (held starts: already up)
            "away": jp.array(0.0),                               # picked cube away from the hand (drop latch)
            "bad_rel": jp.array(0.0),                            # bad-release penalty paid (latch)
            "rel_pos": jp.zeros(3),                              # cube position when let go in the slot
        }
        metrics = {k: jp.array(0.0) for k in
                   ("reach", "grasp", "lift", "stage", "carry", "place", "release", "clear", "disturb",
                    "reach_progress", "carry_progress", "retreat", "action_rate", "success", "placed",
                    "pos_err", "track", "path_err", "pickup", "release_event", "drop_early", "efficiency",
                    "off_path", "obstacle", "obstacle_depth", "hint", "place_yaw", "bad_release", "knock")}
        obs = self._get_obs(data, info)
        return State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    # ------------------------------------------------------------------ step
    def step(self, state: State, action: jax.Array) -> State:
        cfg, info = self._config, dict(state.info)
        a = jp.clip(action, -1.0, 1.0)
        a = jp.where(info["mirror"] > 0, spec.mirror_action(a, xp=jp), a)   # back to the real scene
        act, flags = a[:spec.ACT_SIZE], a[spec.ACT_SIZE:]
        target_q = jp.clip(state.data.ctrl[:7] + act[:7] * spec.JOINT_DELTA,
                           spec.JOINT_LOW, spec.JOINT_HIGH)
        grip = (act[7] + 1.0) * 0.5 * spec.GRIPPER_OPEN
        ctrl = state.data.ctrl.at[:7].set(target_q).at[7].set(grip)
        hint = self._hint(state.data, info)                  # what the policy saw this step
        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)

        rew, terms, success = self._reward(data, info, act, flags)
        # agreeing with the joint-space path hint while it is on (fingers on a cube)
        terms["hint"] = jp.sum((act[:7] - hint) ** 2) * (jp.max(jp.abs(hint)) > 0)
        rew["hint"] = terms["hint"] * cfg.reward.hint
        reward = sum(rew.values())
        cube = data.xpos[self._cube_body][info["active"]]
        dropped = (cube[2] < -0.05) | (jp.abs(cube[:2]) > 1.2).any()
        nan = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        done_flag, give_up = self._flags(flags)
        done = done_flag | give_up | dropped | nan | (success & bool(cfg.end_on_success)) | terms["off_path"]
        info["prev_action"] = act
        if cfg.held_obs_noise > 0:
            rng_e, info["rng"] = jax.random.split(info["rng"])
            redraw = (info["steps"] % cfg.held_obs_every) == 0
            e = jax.random.normal(rng_e, (3,)) * cfg.held_obs_noise
            held_now = info["stage_prev"] > 0                      # holding or past the pre-place point
            info["held_err"] = jp.where(held_now, jp.where(redraw, e, info["held_err"]), 0.0)
        info["steps"] = info["steps"] + 1
        metrics = dict(state.metrics)
        metrics.update({k: jp.asarray(v, jp.float32) for k, v in terms.items() if k in metrics})
        # success metric: placed + hand clear + flag raised (what the runner needs)
        metrics["success"] = (done_flag & success).astype(jp.float32)
        metrics["placed"] = success.astype(jp.float32)
        obs = self._get_obs(data, info)
        reward = jp.where(nan, 0.0, jp.clip(reward, -1e4, 1e4))
        return State(data, obs, reward, done.astype(jp.float32), metrics, info)

    def _flags(self, flags):
        th = self._config.flag_threshold
        give_up = (flags[1] > th) & bool(self._config.train_give_up)
        return flags[0] > th, give_up

    def _reward(self, data, info, act, flags):
        cfg, w = self._config, self._config.reward
        cubes = data.xpos[self._cube_body]
        cube = cubes[info["active"]]
        cube_yaw = yaw_of_mat(data.xmat[self._cube_body][info["active"]])
        ee = data.site_xpos[self._gripper_site]
        width = data.qpos[7]
        target = info["target"]
        d_gc = jp.linalg.norm(cube - ee)
        grasped = (d_gc < 0.02) & (width > 0.016) & (width < 0.0205)
        info["grasped_once"] = jp.maximum(info["grasped_once"], grasped.astype(jp.float32))
        pre = target + jp.array([0.0, 0.0, PRE_PLACE])
        info["pre_reached"] = jp.maximum(
            info["pre_reached"], (grasped & (jp.linalg.norm(cube - pre) < 0.015)).astype(jp.float32))
        goal = jp.where(info["pre_reached"] > 0, target, pre)
        d_goal = jp.linalg.norm(cube - goal)
        pos_err = jp.linalg.norm(cube - target)
        yaw_err = yaw_err4(cube_yaw, info["slot_yaw"])
        in_slot = (pos_err < cfg.success_pos) & (yaw_err < cfg.success_yaw)
        opened = width > 0.03
        clear = in_slot & opened & (ee[2] > target[2] + CLEAR_Z)
        # pre-built wall cubes must not move
        moved = jp.linalg.norm(cubes - info["wall_start"], axis=-1) * info["built"]
        disturb = jp.sum(jp.clip(moved - 0.001, 0.0, None))
        success = clear & (disturb < 0.002)
        released_before = info["released"]
        info["released"] = jp.maximum(info["released"],
                                      (info["pre_reached"] * in_slot * opened).astype(jp.float32))
        release_event = (info["released"] > released_before).astype(jp.float32)
        # mode 4 starts released with rel_pos unset: take the first step's position
        first_rel = (release_event > 0) | ((info["released"] > 0) & (info["steps"] == 0))
        info["rel_pos"] = jp.where(first_rel, cube, info["rel_pos"])
        knock = info["released"] * jp.linalg.norm(cube - info["rel_pos"])
        # opened past the cube after the pre-place point without the cube in its slot (in the air,
        # turned or off): paid once
        bad_now = (info["pre_reached"] > 0) & opened & ~in_slot & (info["released"] == 0) & (info["bad_rel"] == 0)
        info["bad_rel"] = jp.maximum(info["bad_rel"], bad_now.astype(jp.float32))
        holding = jp.where(info["released"] > 0, in_slot.astype(jp.float32),
                                       jp.maximum(grasped.astype(jp.float32),
                                                  info["pre_reached"] * in_slot))
        # progress: distance closed since the last step toward the current stage's goal. Only
        # counted when the stage did not change this step (potential-based within a stage), so
        # grasping/letting go cannot be farmed.
        stage = jp.where(info["pre_reached"] > 0, 2.0, jp.where(holding > 0, 1.0, 0.0))
        # path potential while carrying: arc length left from the path point nearest the gripper
        # plus PATH_LATERAL x the distance to that point
        path = info["path"]
        n_p = path.shape[0]
        ds = jp.sum(jp.linalg.norm(path[1:] - path[:-1], axis=-1)) / (n_p - 1)
        k_near = jp.argmin(jp.sum((path - ee) ** 2, axis=-1))
        d_path = jp.linalg.norm(path[k_near] - ee)
        phi = (n_p - 1 - k_near) * ds + PATH_LATERAL * d_path
        carrying = (stage == 1).astype(jp.float32)
        d_goal_c = jp.where(stage == 1, phi, d_goal)
        d_now = jp.where(stage == 0, d_gc, d_goal_c)
        # events: first pick-up; release in the slot (latch flips this step); cube lost while carrying
        picked_now = grasped & (cube[2] > info["cube_z0"] + PICKUP_Z)
        pickup = picked_now & (info["picked"] == 0)
        info["picked"] = jp.maximum(info["picked"], picked_now.astype(jp.float32))
        # (the cube has left the hand, not a flicker of the grasp test); paid once per drop
        away = (info["picked"] > 0) & (info["pre_reached"] == 0) & (d_gc > 0.04)
        lost = away & (info["away"] == 0)
        info["away"] = away.astype(jp.float32)
        pts = jp.concatenate([data.xpos[self._obst_body], cube[None]], 0)
        depth = wall_penetration(pts, jp.asarray(self._obst_r), info["wall"], xp=jp)
        same = (stage == info["stage_prev"]).astype(jp.float32)
        progress = jp.clip(info["d_prev"] - d_now, -0.05, 0.05) * same
        info["d_prev"], info["stage_prev"] = d_now, stage
        terms = {
            # coarse term: the gripper starts ~0.4 m away in the perceive pose, where tanh(10 d)
            # is flat; fine term for the last centimetres
            # stage-gated so that holding the cube anywhere is never worth more than progress:
            # reach only before holding; grasp/lift only before the pre-place point; after it a
            # constant stage bonus plus carry/place
            "reach": (0.5 * (1 - jp.tanh(2 * d_gc)) + 0.5 * (1 - jp.tanh(10 * d_gc)))
                     * (1 - holding) * (1 - info["pre_reached"]),
            "grasp": grasped.astype(jp.float32) * (1 - info["pre_reached"]),
            "carry": (0.5 * (1 - jp.tanh(2 * d_goal_c)) + 0.5 * (1 - jp.tanh(10 * d_goal_c))) * holding,
            # wide + narrow kernel (the narrow one alone is flat a few cm off the path) and a
            # linear pull back to the path at any distance
            "track": (0.5 * (1 - jp.tanh(d_path / 0.10)) + 0.5 * (1 - jp.tanh(d_path / 0.02))) * carrying,
            "track_lin": d_path * carrying,
            "path_err": d_path * carrying,
            "pickup": pickup.astype(jp.float32),
            "release_event": release_event,
            "drop_early": lost.astype(jp.float32),
            "efficiency": jp.sum(jp.abs(data.actuator_force[:7] * data.qvel[:7])) * cfg.ctrl_dt,
            "lift": jp.clip((cube[2] - info["cube_z0"]) / 0.1, 0.0, 1.0) * grasped * (1 - info["pre_reached"]),
            "stage": info["pre_reached"] * jp.maximum(holding, in_slot.astype(jp.float32)),
            "place": (1 - jp.tanh(100 * pos_err)) * info["pre_reached"],
            "place_yaw": (1 - jp.tanh(yaw_err / np.deg2rad(3.0))) * info["pre_reached"] * grasped,
            "bad_release": bad_now.astype(jp.float32),
            "knock": knock,
            # graded: the gripper command is absolute, so a fully open gripper needs several steps
            # of a large action; reward each mm of opening while the cube sits in the slot
            "release": jp.clip((width - 0.0205) / (0.03 - 0.0205), 0.0, 1.0) * in_slot
                       * info["pre_reached"],
            "clear": clear.astype(jp.float32),
            # linear from 4 cm below the slot (fingers straddling the cube) to the clear height, so
            # the open hand is pulled up rather than pushed down around the cube
            "retreat": jp.clip((ee[2] - target[2] + 0.04) / (CLEAR_Z + 0.04), 0.0, 1.0)
                       * (in_slot & opened) * info["pre_reached"],
            "disturb": disturb,
            "reach_progress": progress * (stage == 0),
            "carry_progress": progress * (stage > 0),
            "action_rate": jp.sum((act - info["prev_action"]) ** 2),
            "pos_err": pos_err,
            # the planned path's wall (not in the model): contact steps (the scored safety count)
            # and how deep the arm / cube reach into it
            "obstacle": (depth > 0).astype(jp.float32),
            "obstacle_depth": depth,
        }
        rew = {k: terms[k] * w[k] for k in
               ("reach", "grasp", "lift", "stage", "carry", "place", "release", "clear", "disturb",
                "reach_progress", "carry_progress", "retreat", "action_rate",
                "track", "track_lin", "pickup", "release_event", "drop_early", "efficiency",
                "obstacle", "obstacle_depth", "place_yaw", "bad_release", "knock")}
        rew["time"] = jp.array(w.time)
        done_flag, give_up = self._flags(flags)
        remaining = cfg.episode_length - info["steps"] - 1
        if cfg.end_on_success:
            # success ends the episode: fill reward for the remaining steps, + done_success if the
            # policy also raised its done flag (teaches the flag); a flag without success fails
            rew["done"] = jp.where(success, w.success_fill * remaining
                                   + jp.where(done_flag, w.done_success, 0.0),
                                   # a wrong done flag also pays the time penalty of the
                                   # steps it skips, so quitting never beats trying
                                   jp.where(done_flag, w.done_fail + w.time * remaining, 0.0))
        else:
            rew["done"] = jp.where(done_flag, jp.where(success, w.done_success, w.done_fail), 0.0)
        rew["give_up"] = jp.where(give_up & ~done_flag, w.give_up, 0.0)
        rew["drop"] = jp.where(cube[2] < -0.05, w.drop, 0.0)
        off = (cfg.path_corridor > 0) & (terms["path_err"] > cfg.path_corridor)
        terms["off_path"] = off
        rew["off_path"] = jp.where(off, w.off_path, 0.0)
        return rew, terms, success

    # ------------------------------------------------------------------ observation
    @staticmethod
    def _bearing(p):
        return jp.arctan2(p[1], p[0])

    def _get_obs(self, data, info) -> jax.Array:
        if not self._config.mirror:
            return self._obs_rotated(data, info, info["frame"])
        # world-frame state, mirrored for walls at -y, then into the wall-bearing frame (the
        # privileged part stays unmirrored, rotated by the episode frame)
        out = self._obs_rotated(data, info, jp.array(0.0))
        world = out["state"] if isinstance(out, dict) else out
        world = jp.where(info["mirror"] > 0, spec.mirror_obs(world, xp=jp), world)
        state = spec.canonicalize_xp(world, info["frame"], xp=jp)
        if not isinstance(out, dict):
            return state
        priv = self._obs_rotated(data, info, info["frame"])["privileged_state"][spec.OBS_SIZE:]
        return {"state": state, "privileged_state": jp.concatenate([state, priv])}

    def _obs_rotated(self, data, info, th) -> jax.Array:
        sid = self._gripper_site
        c, s_ = jp.cos(th), jp.sin(th)

        def rv(v):      # rotate by -theta about z, element-wise (a GPU matmul runs in TF32)
            return jp.stack([c * v[..., 0] + s_ * v[..., 1], -s_ * v[..., 0] + c * v[..., 1],
                             v[..., 2]], -1)
        ee = rv(data.site_xpos[sid])
        rot = jp.swapaxes(rv(jp.swapaxes(data.site_xmat[sid].reshape(3, 3), 0, 1)), 0, 1)
        a = info["active"]
        cube_true = rv(data.xpos[self._cube_body][a])
        yaw_true = yaw_of_mat(data.xmat[self._cube_body][a]) - th
        cube = cube_true + rv(info["cube_bias"][:3] + info["held_err"])   # live estimate (corner cameras)
        cube_yaw = yaw_true + info["cube_bias"][3]
        tgt = rv(info["target_est"])
        y4 = lambda y: jp.array([jp.cos(4 * y), jp.sin(4 * y)])
        c0 = rv(info["cube_est"])
        route = jp.stack([c0.at[2].set(SAFE_Z), tgt.at[2].set(SAFE_Z)])
        parts = {
            "joint_pos": data.qpos[:7].at[0].add(-th),
            "joint_vel": data.qvel[:7],
            "gripper": data.qpos[7:8],
            "joint_target": data.ctrl[:7].at[0].add(-th),
            "prev_action": info["prev_action"],
            "ee_pos": ee,
            "ee_rot": rot[:, :2].T.ravel(),
            "cube_pos": cube,
            "cube_yaw": y4(cube_yaw),
            "cube_rel": cube - ee,
            "target_pos": tgt,
            "target_yaw": y4(info["slot_yaw"] - th),
            "target_rel": tgt - ee,
            "neighbours": jp.asarray(self._neighbours)[info["task"]],
            "waypoints": route.ravel(),
            "skill_time": jp.array([info["steps"] / spec.SKILL_TIMEOUT_STEPS]),
            "cubes_left": jp.array([(9 - info["task"]) / 9.0]),
        }
        ahead, prog = spec.path_features(rv(info["path"]), ee, xp=jp)
        parts["path_ahead"], parts["path_progress"] = ahead, jp.array([prog])
        parts["path_dq"] = self._hint(data, info)
        state = jp.concatenate([jp.asarray(parts[f.name], jp.float32).ravel() for f in spec.OBS_FIELDS])
        if not self._config.privileged_critic:
            return state
        cubes = rv(data.xpos[self._cube_body])
        width = data.qpos[7]
        d_gc = jp.linalg.norm(cube_true - ee)
        grasped = (d_gc < 0.02) & (width > 0.016) & (width < 0.0205)
        priv = jp.concatenate([
            cube_true, y4(yaw_true), cube_true - rv(info["target"]), cube_true - ee,
            data.qpos[7:9], rv(data.qvel[self._cube_qvel(a)][:3]), data.qvel[self._cube_qvel(a)][3:],  # angular: body frame
            jp.stack([info["pre_reached"], info["stage_prev"], grasped.astype(jp.float32)]),
            ((cubes - rv(info["wall_start"])) * info["built"][:, None]).ravel() * 100.0,
        ]).astype(jp.float32)
        return {"state": state, "privileged_state": jp.concatenate([state, priv])}

    def _hint(self, data, info):
        """The path_dq observation (world frame: joint deltas are the same in every frame, rotating
        about the base only shifts joint 1)."""
        ee = data.site_xpos[self._gripper_site]
        ahead, _ = spec.path_features(info["path"], ee, xp=jp)
        return spec.path_dq(data.xaxis[self._arm_jnt], data.xanchor[self._arm_jnt],
                            data.qfrc_bias[:7] / self._kp, data.qpos[:7], data.ctrl[:7],
                            ee, ahead[0], data.qpos[7], xp=jp)

    def _cube_qvel(self, a):
        """qvel indices of the active cube's free joint (6 dofs)."""
        return jp.asarray(self._cube_vadr)[a] + jp.arange(6)
