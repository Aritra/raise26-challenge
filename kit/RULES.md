# RAISE'26 Tricolour Wall Challenge: rules

> **DRAFT, 10 Dec 2026.** Items marked **[TBC]** await an organiser decision. Every number below is
> taken from the scoring code (`raise26_challenge/metrics.py`, `runner.py`, `scorer.py`,
> `validate.py`). Code and rules are kept in sync. Rules and scoring are frozen with kit v1.0 on
> 16 Dec 2026 and do not change after 19 Dec 2026 without an announced organiser decision.

## 1. The task

A simulated Franka Emika Panda arm (MuJoCo) builds a 3 x 3 wall of 4 cm cubes on a wooden
platform: green bottom row, white middle row, saffron top row, like the Indian tricolour. Nine
cubes (3 of each colour) lie on the table. Where the platform, the cubes and any obstacles are
changes from scene to scene.

| level | what must be built | obstacles |
| --- | --- | --- |
| L1 | bottom (green) row: 3 slots | none |
| L2 | full wall: 9 slots | none |
| L3 | full wall: 9 slots | walls of a published shape set (up to 0.5 m tall, possibly across the direct paths); some cubes deliberately unreachable |

Randomisation (`raise26_challenge/ranges.yaml`):
- **Cubes:** uniform in x 0.25–0.80 m, y −0.50–0.50 m, 0.35–0.75 m from the robot base, any
  yaw, at least 9 cm apart.
- **Platform:** centre x 0.50–0.60 m, |y| 0.24–0.34 m on either side of the robot, yaw ±15°.

## 2. What your policy gets and gives

One ONNX network (or one graph chaining several networks) drives the whole episode at **50 Hz**
(`spec.CTRL_DT` = 0.02 s).

**Inputs** (declare only the ones you use; shapes in `raise26_challenge/spec.py`):
- `images`: the bird's-eye camera and four corner cameras, 640 x 480 RGB, lens-distorted like
  real cameras;
- `proprio`: the robot's own readings (joint angles, velocities, torques and targets, gripper
  opening, hand pose, previous action, episode time);
- `rows`: rows the scene asks for (1 or 3);
- `state_in`: your own recurrent state, at most 1024 floats, zero at the episode start.

**Outputs:**
- `action`: 8 values in [−1, 1]. The first seven are joint-target changes of up to 0.04 rad
  per step; the last is the gripper, −1 closed to +1 open.
- `finished`: a logit; a value > 0 ends the episode.
- `state_out`: only if you use `state_in`.

**Published for your design** (`raise26_challenge/calibration.yaml`, `cameras.yaml`):
- full camera calibration: intrinsics, lens distortion, extrinsics, and every camera pair's
  relative pose, baseline, essential and fundamental matrices;
- robot limits and start pose;
- table, cube, platform and slot geometry;
- the obstacle shape set and the randomisation ranges;
- the reach map (`reach_map.py`).

**Never given during an episode:** simulator ground truth (poses of the cubes, the platform or
the obstacles). Your policy must work from the camera feeds and the robot's readings.

## 3. Episodes

- **Start:** the arm starts in the published perceive pose.
- **End:** the episode ends when `finished` > 0, or after **15000 steps (300 s)**.
- **Settle:** the arm is then held still for **2 s**. A wall cube that moves more than 2 mm
  during the settle, or is still moving faster than 5 mm/s at its end, makes the wall
  **not still**. A wall that is not still scores 0 placement and 0 compactness.

## 4. Metrics per scene

| metric | definition | better | weight |
| --- | --- | --- | --- |
| placement | share of the level's slots holding a right-colour cube within **10 mm** (centre) and **10°** (yaw, modulo 90°) of the slot; stillness-gated **[TBC: tolerances]** | higher | 30 |
| compactness | V_ideal / V_actual of the platform-aligned bounding box around the correctly placed cubes (gaps, overhang and tilt enlarge it), times the placed share; stillness-gated | higher | 20 |
| time | control steps used ÷ correctly placed cubes | lower | 15 |
| efficiency | energy, Σ over steps and arm joints of abs(torque × joint velocity) × dt (J) ÷ correctly placed cubes | lower | 15 |
| smoothness | mean over steps of the squared change of the action vector | lower | 20 |

**Safety penalty points**, subtracted after scaling by **0.1** (`scorer.SAFETY_SCALE`):

| event | points | after scaling |
| --- | --- | --- |
| a step with the arm (links 5–7, hand, fingers) touching an obstacle | 1 per step | 5 per second of contact |
| a cube off the table at the end | 5 per cube | 0.5 per cube |
| a step with any arm joint within 0.01 rad of its limit | 0.1 per step | 0.5 per second |
| a step with the robot pressing on the table harder than 100 N | 1 per step | 5 per second |

## 5. Ranking

For every scene of the evaluation set, teams are ranked on each metric:
- **Rank points:** best 1, worst 0, linear in rank, with ties sharing the average.
- **No placement:** a team that places no cube correctly in a scene gets the worst rank on
  every metric of that scene.
- **Scene score:** the weighted rank points (weights in Section 4, 100 in total) minus the
  scaled safety penalty.
- **Level weights:** each scene's score is multiplied so that the levels count **L1 20%, L2 30%,
  L3 50%** whatever the number of scenes per level. With the 6/6/18 evaluation mix that is
  x1.0 for an L1 scene, x1.5 for L2 and x0.83 for L3 (`scorer.level_factors`).

A team's score is the sum over all evaluation scenes. Highest score wins.

**Safeguards:**
- **Penalties never add points.** Penalties are counted by the evaluator from the simulation,
  never taken from the policy's outputs. They are never negative, so they can only lower a score.
- **Broken actions:** an action with a non-finite value (NaN or infinity) is replaced by a zero
  action for that step.
- **Broken metrics:** a non-finite metric value ranks worst.

**No theoretical maximum:** no per-scene maximum or reference normalisation is used; scores are
relative to the other teams. Scoring is deterministic: the same submission on the same scenes
always gives the same numbers.

## 6. Evaluation scenes

- **Hidden set:** 30 scenes, 6 x L1, 6 x L2, 18 x L3, drawn once from the same generator as the
  practice scenes with a cryptographic random generator. Identical for every team and kept
  private; they are never chosen or changed based on any policy's results.
- **Practice:** practice scenes are any seed of the same generator (`episode_scene.sample(seed,
  level)`). The kit's practice set (`suite.PRACTICE_60`: seeds 100–159) has the same level mix.
- **Kit baseline:** its scores on the hidden set are published (numbers only, no seeds or
  layouts), so teams know the starting point.

## 7. Submissions

A submission is a folder (zip) with:
- `policy.onnx`: opset 17, standard ONNX operators only (allow-list in `validate.py`), at
  most **50 MB**, input and output names and shapes as in Section 2;
- `policy.yaml`: team name, members, `recurrent: true|false`, `kit: true|false`, plus the kit
  options in `validate.py` when `kit: true`.

**Two routes:**
- **`kit: false`:** your network drives the whole episode.
- **`kit: true`:** the evaluator runs its own pinned copy of the kit's perception, task planner
  and motion planner, and your network is the per-cube skill (`skill_spec.py`). Your local
  changes to the kit have no effect on your score.

**Running:** only ONNX networks run on the evaluator, never team Python code. Networks run with
onnxruntime on the CPU, single-threaded.

**Validation:** run `python -m raise26_challenge.validate <folder>` before submitting. The
evaluator runs the same checks (files, size, opset, operators, names and shapes, recurrent
state pairing, a short dry run with finite outputs); a submission that fails them is not scored.

## 8. Fair play

- **Inputs:** use only the inputs in Section 2. Training on simulator ground truth (for example,
  to label images or as a privileged critic) is fine; reading it at evaluation is not possible.
- **Seeds:** do not try to identify or target the hidden scenes.
- **Joint work:** one submission per team per deadline **[TBC: submission count and team
  size]**. Sharing code between teams is not allowed **[TBC]**.
- **Disputes:** the organisers' decision on rule questions is final; clarifications are
  published to all teams.

## 9. Timeline [TBC]

| date | |
| --- | --- |
| 16 Dec 2026 | kit v1.0 frozen (scoring, rules, interfaces) |
| 19 Dec 2026 | workshop, kit released, challenge opens |
| after the workshop | hidden-set scorer and leaderboard; a real-time runner (per-step deadline about 20 ms, actuator delay, sensor noise) may be added and will be announced before it counts |
| 26 Jan 2027 (Republic Day) | submission deadline |
| after 26 Jan 2027 | evaluation on the hidden scenes, results and showcase (date to be announced) |
