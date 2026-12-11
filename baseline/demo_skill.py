"""Simple IK demonstration skill (kit): pick the current cube, carry it over its slot, place it.

Uses only what the skill policy observes at the start of the skill (kit perception's cube
estimate and yaw, the target slot estimate and yaw, the arm state), so it is a fair teacher for
imitation learning. It plans joint-space waypoints with damped least-squares IK and tracks them in
the spec action space (joint-target deltas + absolute gripper), then raises the done flag.

It is deliberately simple: straight lines, no obstacle avoidance, no in-hand correction. It is the
baseline's teacher for L1 (bottom row, no obstacles), not a reference controller.

  demo = DemoSkill(env)                       # env: env_train.SingleCubeSkill
  plan = demo.plan(state)                     # batched State (numpy views), once per skill
  for t in range(...):
      action = demo.act(plan, state)          # [N, 10] in the env's action space
      state = step(state, action)
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from raise26_challenge import env_train as E
from raise26_challenge import scene as S
from raise26_challenge import skill_spec as spec

OPEN, CLOSED = 1.0, -1.0
SITE_ABOVE_CUBE = 0.008      # gripper site above the cube centre when grasping (pads centred)
CARRY_CLEARANCE = 0.03       # extra height above the pre-place point while carrying
RELEASE_Z = 0.011            # gripper site above the slot at release (cube ~3 mm above its slot)
CLEAR_LIFT = 0.07            # gripper site above the slot after the final lift
SECOND_CORRECTION = 8        # descent waypoint (of 11) at which the cube estimate is re-read


@dataclass
class Plan:
    target: np.ndarray       # [N, S, 7] arm position targets (gravity compensated)
    grip: np.ndarray         # [N, S] +1 open / -1 closed
    rate: np.ndarray         # [S] max |action| per joint while tracking the segment
    min_steps: np.ndarray    # [S] minimum steps in a segment (settling)
    seg: np.ndarray          # [N] current segment
    t_seg: np.ndarray        # [N] steps spent in the current segment
    slot: np.ndarray         # [N, 3] target slot estimate
    slot_yaw: float
    corrected: np.ndarray    # [N] number of in-hand corrections applied (0, 1, 2)
    pos: np.ndarray | None = None    # [N, S, 3] gripper-site waypoint positions
    rot: np.ndarray | None = None    # [N, S, 3, 3] gripper-site waypoint orientations
    t_goal: np.ndarray | None = None  # [N] steps since the current joint goal was re-solved


def _rot_about_z(dyaw, r):
    c, s = np.cos(dyaw), np.sin(dyaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ r


class DemoSkill:
    def __init__(self, env: E.SingleCubeSkill, tol: float = 1e-4):
        self.tol = tol           # joint-target tolerance for "segment reached" (raise with action noise)
        self.env = env
        m = env.mj_model
        self.m, self.d = m, mujoco.MjData(m)
        self.site = m.site("gripper").id
        h = mujoco.MjData(m)
        S.reset_home(m, h, "home")
        self.r_home = E.vertical(h.site_xmat[self.site].reshape(3, 3))
        self.yaw_home = np.arctan2(self.r_home[1, 0], self.r_home[0, 0])
        axis = h.body("left_finger").xpos - h.body("right_finger").xpos
        self.phi_fingers = np.arctan2(axis[1], axis[0])
        self.q_home = h.qpos[:7].copy()

    def _ik(self, pos, rot, seeds):
        """IK from several seeds; keeps the best (the perceive pose alone can get stuck)."""
        best = None
        for q0 in seeds:
            q, err = E.solve_ik(self.m, self.d, self.site, np.asarray(pos, float), rot,
                                np.asarray(q0, float), iters=300)
            if best is None or err < best[1]:
                best = (q, err)
            if err < 1e-3:
                break
        return best

    # ------------------------------------------------------------------ planning
    def _grasp_rot(self, cube_yaw):
        """Pointing down, fingers square to the cube faces, nearest the home wrist yaw."""
        dyaw = (cube_yaw - self.yaw_home + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return _rot_about_z(dyaw, self.r_home)

    def _place_rot(self, slot_yaw):
        """Fingers closing along the stacking-area x axis (neighbours touch along the row)."""
        dyaw = (slot_yaw - self.phi_fingers + np.pi / 2) % np.pi - np.pi / 2
        return _rot_about_z(dyaw, self.r_home)

    def _waypoints(self, cube, cube_yaw, target, slot_yaw):
        """List of (site position, rotation, grip, rate, min_steps)."""
        rg, rp = self._grasp_rot(cube_yaw), self._place_rot(slot_yaw)
        z_carry = target[2] + E.PRE_PLACE + SITE_ABOVE_CUBE + CARRY_CLEARANCE
        pre = target + np.array([0, 0, E.PRE_PLACE + SITE_ABOVE_CUBE])
        w = [(cube + [0, 0, 0.08], rg, OPEN, 1.0, 10)]
        for h in np.linspace(0.08, SITE_ABOVE_CUBE, 6)[1:]:                     # descend
            w.append((cube + [0, 0, h], rg, OPEN, 0.25, 3))
        w.append((cube + [0, 0, SITE_ABOVE_CUBE], rg, CLOSED, 0.25, 12))      # close
        w.append((np.r_[cube[:2], z_carry], rg, CLOSED, 0.5, 5))             # lift
        for f in np.linspace(0, 1, 5)[1:]:                                     # carry, turn
            xy = (1 - f) * cube[:2] + f * target[:2]
            w.append((np.r_[xy, z_carry], self._blend(rg, rp, f), CLOSED, 0.6, 3))
        w.append((pre, rp, CLOSED, 0.3, 10))                                   # pre-place
        return w + self._place_waypoints(target, rp, np.array([0, 0, SITE_ABOVE_CUBE]))

    @staticmethod
    def _place_waypoints(target, rot, offset):
        """Straight descent, release and lift. `offset` = gripper site - cube centre (in hand)."""
        w = []
        top = E.PRE_PLACE + SITE_ABOVE_CUBE
        for h in np.linspace(top, RELEASE_Z, 12)[1:]:                         # straight down
            w.append((target + offset + [0, 0, h - SITE_ABOVE_CUBE], rot, CLOSED, 0.08, 3))
        rel = target + offset + [0, 0, RELEASE_Z - SITE_ABOVE_CUBE]
        w.append((rel, rot, CLOSED, 0.08, 10))                                 # settle
        w.append((rel, rot, OPEN, 0.08, 12))                                   # release
        w.append((target + [0, 0, CLEAR_LIFT], rot, OPEN, 0.25, 5))            # lift clear
        return w

    @staticmethod
    def _blend(r0, r1, f):
        """Rotation about z from r0 toward r1 (both point down)."""
        y0, y1 = np.arctan2(r0[1, 0], r0[0, 0]), np.arctan2(r1[1, 0], r1[0, 0])
        dy = (y1 - y0 + np.pi) % (2 * np.pi) - np.pi
        return _rot_about_z(f * dy, r0)

    def plan(self, state) -> Plan:
        info = state.info
        q_now = np.asarray(state.data.qpos[:, :7], float)
        cube = np.asarray(info["cube_est"], float)
        cube_yaw = np.asarray(info["cube_yaw_est"], float)
        target = np.asarray(info["target_est"], float)
        slot_yaw = float(self.env._slot_yaw[0])      # the demo works with the default wall pose
        targets, grips, poss, rots = [], [], [], []
        for i in range(len(q_now)):
            q, ti, gi = q_now[i], [], []
            wp = self._waypoints(cube[i], cube_yaw[i], target[i], slot_yaw)
            for pos, rot, grip, _, _ in wp:
                q, _ = self._ik(pos, rot, [q, self.q_home])
                # the env clips joint targets to the limits; plan the clipped target so that
                # "reached" can trigger
                ti.append(np.clip(E.hold_ctrl(self.m, q), spec.JOINT_LOW, spec.JOINT_HIGH))
                gi.append(grip)
            targets.append(ti)
            grips.append(gi)
            poss.append([np.asarray(x[0], float) for x in wp])
            rots.append([x[1] for x in wp])
        w = self._waypoints(cube[0], cube_yaw[0], target[0], slot_yaw)
        n = len(q_now)
        self.pre_idx = len(w) - len(self._place_waypoints(target[0], np.eye(3), np.zeros(3))) - 1
        return Plan(np.asarray(targets, np.float32), np.asarray(grips, np.float32),
                    np.array([x[3] for x in w], np.float32), np.array([x[4] for x in w]),
                    np.zeros(n, int), np.zeros(n, int), target, slot_yaw, np.zeros(n, int),
                    np.asarray(poss), np.asarray(rots), np.zeros(n, int))

    def _correct(self, plan: Plan, i: int, state, start_k: int = 0):
        """Re-plan env i's descent (from descent waypoint start_k on) from the live cube estimate
        (in-hand pose, as observed)."""
        obs = state.obs["state"] if isinstance(state.obs, dict) else state.obs
        cube = spec.obs_field(obs[i], "cube_pos").astype(float)
        c4 = spec.obs_field(obs[i], "cube_yaw")
        cube_yaw4 = np.arctan2(c4[1], c4[0]) / 4
        site = np.asarray(state.data.site_xpos[i, self.site], float)
        rot = np.asarray(state.data.site_xmat[i, self.site], float).reshape(3, 3)
        dyaw = (plan.slot_yaw - cube_yaw4 + np.pi / 4) % (np.pi / 2) - np.pi / 4
        rot = _rot_about_z(dyaw, E.vertical(rot))
        offset = _rot_about_z(dyaw, np.eye(3)) @ (site - cube)   # site - cube after the turn
        q = np.asarray(state.data.qpos[i, :7], float)
        for k, (pos, r, _, _, _) in enumerate(self._place_waypoints(plan.slot[i], rot, offset)):
            if k < start_k:
                continue
            q, _ = E.solve_ik(self.m, self.d, self.site, np.asarray(pos, float), r, q)
            plan.target[i, self.pre_idx + 1 + k] = np.clip(E.hold_ctrl(self.m, q),
                                                           spec.JOINT_LOW, spec.JOINT_HIGH)
            if plan.pos is not None:
                plan.pos[i, self.pre_idx + 1 + k] = pos
                plan.rot[i, self.pre_idx + 1 + k] = r
        plan.corrected[i] += 1

    # ------------------------------------------------------------------ control
    def act(self, plan: Plan, state) -> np.ndarray:
        """Action for the current state; advances each env's segment when its targets are
        reached (and the segment's minimum time has passed). Done flag after the last one."""
        n, n_seg = plan.target.shape[:2]
        ctrl = np.asarray(state.data.ctrl[:, :7])
        idx = np.minimum(plan.seg, n_seg - 1)
        goal = plan.target[np.arange(n), idx]
        err = goal - ctrl
        reached = (np.abs(err).max(1) < self.tol) & (plan.t_seg >= plan.min_steps[idx])
        finished = plan.seg >= n_seg
        plan.seg = np.where(reached & ~finished, plan.seg + 1, plan.seg)
        plan.t_seg = np.where(reached, 0, plan.t_seg + 1)
        for i in np.flatnonzero((plan.seg == self.pre_idx + 1) & (plan.corrected == 0)):
            self._correct(plan, i, state)       # settled above the slot: correct for the grasp
        # again ~13 mm above the slot, before the cube enters the guide frame (the arm drifts a
        # few mm during the 6 cm descent)
        k2 = SECOND_CORRECTION
        for i in np.flatnonzero((plan.seg == self.pre_idx + 1 + k2) & (plan.corrected == 1)):
            self._correct(plan, i, state, start_k=k2)
        idx = np.minimum(plan.seg, n_seg - 1)
        goal = plan.target[np.arange(n), idx]
        rate = plan.rate[idx][:, None]
        a = np.zeros((n, spec.ACT_SIZE + 2), np.float32)
        a[:, :7] = np.clip((goal - ctrl) / spec.JOINT_DELTA, -rate, rate)
        a[:, 7] = plan.grip[np.arange(n), idx]
        done = plan.seg >= n_seg
        a[:, spec.ACT_SIZE] = np.where(done, 1.0, -1.0)      # done flag
        a[:, spec.ACT_SIZE + 1] = -1.0                        # never give up
        return a

    def act_feedback(self, plan: Plan, state, pos_tol=0.008, transit_tol=0.02, rot_tol=0.35,
                     resolve_every=10) -> np.ndarray:
        """Expert labels for states the demo did not choose (DAgger).

        ``act`` tracks joint-space targets, so a learner that reaches a waypoint in another arm
        configuration (the arm is redundant) never "reaches" it and the labels pull it back.
        Up to the pre-place point a segment is reached when the gripper site is at the waypoint
        pose (8 mm at the grasp point, gripper changes and pre-place; 20 mm in transit), the expert may skip ahead to any later waypoint with the same gripper command, and
        joint goals are re-solved by IK from the current configuration. The placing phase tracks
        joint targets as ``act`` does: the in-hand correction re-plans them from the current
        configuration anyway."""
        n, n_seg = plan.target.shape[:2]
        qpos = np.asarray(state.data.qpos[:, :7], float)
        ctrl = np.asarray(state.data.ctrl[:, :7])
        site = np.asarray(state.data.site_xpos[:, self.site], float)
        smat = np.asarray(state.data.site_xmat[:, self.site], float).reshape(n, 3, 3)
        width = np.asarray(state.data.qpos[:, 7], float)
        info = state.info
        cube = np.asarray(state.data.xpos)[np.arange(n), self.env._cube_body[np.asarray(info["active"])]]
        holding = (width < 0.022) & (np.linalg.norm(cube - site, axis=1) < 0.03)
        old = plan.seg.copy()
        for i in range(n):
            g = plan.seg[i]
            if g >= n_seg:
                continue
            if 0 < g <= self.pre_idx and plan.grip[i, g] < 0 < plan.grip[i, g - 1]:
                # close segment: done once the fingers hold the cube, wherever the hand is (a
                # learner that lifts early must not be told to go back down)
                if holding[i] and plan.t_seg[i] >= 3:
                    plan.seg[i] = g + 1
                continue
            if g > self.pre_idx:            # placing: joint targets, as in act()
                if (np.abs(plan.target[i, g] - ctrl[i]).max() < self.tol
                        and plan.t_seg[i] >= plan.min_steps[g]):
                    plan.seg[i] = g + 1
                continue
            new = g
            for k in range(g, self.pre_idx + 1):
                if plan.grip[i, k] != plan.grip[i, g]:
                    break
                e_r = 0.5 * np.linalg.norm(sum(np.cross(smat[i][:, j], plan.rot[i, k][:, j])
                                               for j in range(3)))
                # tight where it matters (grasp point, gripper changes, pre-place), loose in transit
                key = (k == self.pre_idx or plan.grip[i, k + 1] != plan.grip[i, k]
                       or (k > 0 and plan.grip[i, k - 1] != plan.grip[i, k]))
                tol = pos_tol if key else transit_tol
                if (np.linalg.norm(site[i] - plan.pos[i, k]) < tol and e_r < rot_tol
                        and (k > g or plan.t_seg[i] >= plan.min_steps[g])):
                    new = k + 1
            plan.seg[i] = new
        plan.t_seg = np.where(plan.seg != old, 0, plan.t_seg + 1)
        for i in np.flatnonzero((plan.seg == self.pre_idx + 1) & (plan.corrected == 0)):
            self._correct(plan, i, state)
        for i in np.flatnonzero((plan.seg == self.pre_idx + 1 + SECOND_CORRECTION)
                                & (plan.corrected == 1)):
            self._correct(plan, i, state, start_k=SECOND_CORRECTION)
        plan.t_goal = np.where(plan.seg != old, 0, plan.t_goal + 1)
        for i in np.flatnonzero(((plan.seg != old) | (plan.t_goal >= resolve_every))
                                & (plan.seg <= self.pre_idx)):
            k = plan.seg[i]
            q, _ = E.solve_ik(self.m, self.d, self.site, plan.pos[i, k], plan.rot[i, k],
                              qpos[i], iters=50)
            plan.target[i, k] = np.clip(E.hold_ctrl(self.m, q), spec.JOINT_LOW, spec.JOINT_HIGH)
            plan.t_goal[i] = 0
        idx = np.minimum(plan.seg, n_seg - 1)
        goal = plan.target[np.arange(n), idx]
        rate = plan.rate[idx][:, None]
        a = np.zeros((n, spec.ACT_SIZE + 2), np.float32)
        a[:, :7] = np.clip((goal - ctrl) / spec.JOINT_DELTA, -rate, rate)
        a[:, 7] = plan.grip[np.arange(n), idx]
        a[:, spec.ACT_SIZE] = np.where(plan.seg >= n_seg, 1.0, -1.0)
        a[:, spec.ACT_SIZE + 1] = -1.0
        return a
