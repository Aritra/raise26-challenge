# Pretrained kit baseline skill (try 65)

- `submission/`: ready-to-score route-B submission (`policy.onnx` + `policy.yaml`, `kit: true`,
  `max_row: 2`, `placement_check: false`). Score it: `python -m raise26_challenge.suite kit/pretrained/submission --scenes practice --out results/`.
- `checkpoint/`: the PPO checkpoint it was exported from. Fine-tune it with
  `python baseline/train_skill.py --out runs/my_skill --init-from kit/pretrained/checkpoint ...`
  using the same observation flags (`--max-row 2 --canonical-frame --mirror`, architecture `base`);
  see `train_config.json` and the Colab notebook, section 5.2.
- `train_config.json`: the settings it was trained with (80M steps, 8192 environments, fine-tuned
  from try 64, which was trained on all three wall rows from try 60).

Baseline scores (organiser suite, 10 Dec 2026; placement per level, L1 / L2 / L3):
60 practice scenes 0.86 / 0.67 / 0.54. The hidden evaluation scores are published on the
challenge page.
