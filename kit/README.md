# RAISE'26 Tricolour Wall Challenge: student kit

A Franka Panda arm must stack 9 cubes (3 green, 3 white, 3 saffron) into a 3 x 3 wall shaped
like the Indian tricolour (green bottom row, white middle, saffron top), on a platform whose
pose changes every scene, avoiding obstacles. You design the controller; we evaluate it on 30
hidden scenes.

> **DRAFT, 10 Dec 2026.** The kit is frozen as v1.0 on 16 Dec. Until then, names and paths may
> still change.

## 1. The problem

**At every control step (`spec.CTRL_DT`) your submission receives:**

| input | what | shape |
| --- | --- | --- |
| `images` | bird's-eye camera + four corner cameras, RGB, order `spec.CAMERAS` | uint8 [1, 5, 480, 640, 3] |
| `proprio` | robot readings: joint angles, velocities, torques, targets, gripper, hand pose, previous action, episode time (`spec.PROPRIO_FIELDS`) | float32 [1, 48] |
| `rows` | rows the scene asks for: 1 (L1) or 3 (L2, L3) | float32 [1, 1] |
| `state_in` | your own memory, zeros at the start (optional) | float32 [1, R] |

**It returns** `action` (8 numbers in [-1, 1]: seven joint-target deltas of up to 0.04 rad per
step, and the gripper from -1 closed to +1 open) and `finished` (a logit; > 0 ends the episode).

**Published for your design, fixed for every scene** (`raise26_challenge/calibration.yaml`):
- **Camera calibration:** the feeds are lens-distorted like real cameras. For each of the five
  cameras: the camera matrix `K` and the lens distortion coefficients `dist` (OpenCV k1 k2 p1
  p2 k3; undistort with `cv2.undistort(img, K, dist)`), the extrinsics `T_world_from_cam` /
  `T_cam_from_world` and the projection `P = K [R|t]` (for undistorted pixels). For each of the
  10 camera pairs: the relative pose `R_j_from_i`, `t_j_from_i`, the baseline, and the essential
  and fundamental matrices `E`, `F` (undistorted pixels).
- **Robot:** base pose, joint limits, gripper range and the start pose.
- **Physical space:** table, cube (4 cm), platform and slot geometry (40 mm pitch), the
  obstacle shape set and heights, and the randomisation ranges of cubes and platform.
- **Reach map** (`raise26_challenge/reach_map.py`, `data/reach_map.npz`): where the gripper can
  point straight down, graded unreachable / extreme / moderate / safe for four hand yaws, plus a
  per-scene feasibility report.

**Not given:** where the platform, cubes and obstacles are in a scene. Find them from the
cameras.

**Levels:**

| level | task |
| --- | --- |
| L1 | bottom (green) row, no obstacles |
| L2 | full wall, no obstacles |
| L3 | full wall with obstacles: walls up to 0.5 m may stand across the paths, and some cubes are deliberately unreachable |

The hidden evaluation set is 30 scenes, 6 x L1, 6 x L2 and 18 x L3, from the same generator as the
practice scenes.

**Scoring** (details in `kit/RULES.md`):

| metric | what |
| --- | --- |
| placement | right-colour cubes in their slots, wall still for 2 s |
| compactness | how tightly the placed cubes sit |
| time | steps to finish, per placed cube |
| energy | joint work, per placed cube |
| smoothness | how much the action changes from step to step |
| safety | points subtracted for arm-obstacle contact, cubes off the table, joint-limit hits, hard table pushes |

Teams are ranked on each metric; the ranks are weighted and summed.

## 2. Your design, your choice

Any architecture works, as long as it runs as ONNX networks (no team Python runs on the
evaluator):

- **End to end:** one network from the five images and the robot readings to motor commands.
- **Modular:** a chain such as camera feeds -> 3D obstacle / scene map -> trajectory planner ->
  a controller that tracks the trajectory smoothly, exported as one ONNX graph.
- **Inside the kit** (`kit: true`): keep the kit's perception and planners and train only the
  per-cube skill. This is how the baseline works.

| | route A: your own pipeline | route B: your skill inside the kit |
| --- | --- | --- |
| `policy.yaml` | `kit: false` | `kit: true` |
| network signature | episode: `spec.py` | per cube: `skill_spec.py` |
| perception and planning | yours | the evaluator's pinned copy of the kit's |
| start from | the template in the notebook (section 4) | the pretrained skill in `kit/pretrained/` |

In route B the evaluator runs its own copy of the kit modules, fed only with the camera feeds
and robot readings. Editing the kit locally, for example to feed it true poses, does not change
your score.

## 3. The kit baseline (one possible design)

```
5 camera feeds -> perception -> task planner -> motion planner -> skill policy (RL, ONNX) -> robot
```

- **Perception** (`perception.py`): colour segmentation of the bird's-eye and corner feeds
  gives the cube poses, the platform pose and an obstacle height map.
- **Task planner** (`task_planner.py`): fills the wall green left to right, then white, then
  saffron, taking the nearest reachable cube of the right colour for each slot.
- **Motion planner** (`motion_planner.py`): plans collision-free transfer paths over or around
  the mapped obstacles.
- **Skill** (`env_train.py`, `baseline/train_skill.py`): a PPO policy trained in MuJoCo MJX on
  thousands of random single-cube scenes. It follows the planned path, grasps, carries and
  places one cube.

The baseline's scores on the hidden scenes are published so that you know where to start
(see the challenge page).

## 4. Using the kit

```bash
pip install -r requirements.txt                       # pinned versions (Python 3.13)
export MUJOCO_GL=egl                                  # headless rendering
```

| task | how |
| --- | --- |
| make a practice scene | `ES.sample(seed, level)` (`raise26_challenge/episode_scene.py`); any seed, any level |
| ground truth for training labels | `scene.cubes`, `scene.stack_pos`, `scene.stack_yaw`, `scene.structures` (training only; never available to your network at evaluation) |
| the camera feeds a policy sees (lens-distorted) | `runner.Sensors(m, d, lens.FeedRenderer(m), ...).images` |
| run one episode | `runner.run_episode(scene, scorer.load_policy(folder))` |
| record a six-tile video | `recording.SixTileRecorder`, or `scripts/render_kit_episode.py <folder> out.mp4 --seed 104 --level 3` |
| check a submission | `python -m raise26_challenge.validate <folder>` |
| score on the practice scenes | `python -m raise26_challenge.suite <folder> --scenes practice --out results/ --jobs 4` |
| reach query | `ReachMap.load().grade([x, y, z])`; `reach_map.scene_report(scene)` |
| fine-tune the baseline skill | `python baseline/train_skill.py --out runs/my_skill --init-from kit/pretrained/checkpoint ...` (flags in the notebook) |
| export a skill to ONNX | `python baseline/export_onnx.py --out <folder>/policy.onnx <checkpoint>` |

## 5. The Colab notebook

`notebooks/student_colab.ipynb` walks through everything above on Google Colab:

| section | what it does |
| --- | --- |
| 1 | setup: GPU runtime, kit install, Google Drive for checkpoints |
| 2 | the kit: scenes, the five feeds, calibration (with a projection and two-view triangulation example), robot readings, reach map |
| 3 | how a submission is run and scored |
| 4 | route A: a minimal valid episode network (template) and the validator |
| 5 | route B: watch the pretrained baseline, fine-tune it with PPO on the GPU, export it |
| 6 | score on practice scenes and package the submission |

Set `QUICK = True` for a first pass (a few minutes), then `QUICK = False` to train for real.
Colab's free GPU suits fine-tuning the state-based skill. Vision RL from scratch needs more
compute than Colab gives: train perception with supervised labels from practice scenes instead,
or use your own GPU.

## 6. Submitting

A folder (zip) with `policy.onnx` (opset 17, standard operators, at most 50 MB) and
`policy.yaml` (team, members, `recurrent`, `kit`, plus the kit options in `validate.py` for
route B). Run the validator before submitting: the evaluator runs the same checks.
