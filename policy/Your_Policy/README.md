# SmolVLA Evaluation in RoboTwin

This policy adapter loads a LeRobot `smolvla` checkpoint inside RoboTwin's
single-process evaluation loop.

## 1) Prepare RoboTwin -> LeRobot dataset

From the repository root:

```bash
python scripts/prepare_robotwin_lerobot_dataset.py \
  --task click_bell \
  --task-config aloha-agilex_clean_50 \
  --max-episodes 50
```

Expected dataset output:

- `data/lerobot/robotwin/click_bell_aloha-agilex_clean_50`
- repo id used by LeRobot: `robotwin/click_bell_aloha-agilex_clean_50`

## 2) Fine-tune `smolvla_base`

Use a command like:

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=robotwin/click_bell_aloha-agilex_clean_50 \
  --dataset.root="data/lerobot/robotwin/click_bell_aloha-agilex_clean_50" \
  --rename_map='{"observation.images.front_camera_rgb":"observation.images.camera1","observation.images.head_camera_rgb":"observation.images.camera2","observation.images.left_camera_rgb":"observation.images.camera3"}' \
  --batch_size=64 \
  --steps=200 \
  --output_dir=outputs/train/my_smolvla \
  --job_name=my_smolvla_training \
  --wandb.enable=true \
  --policy.push_to_hub=false \
  --log_freq=10 \
  --save_freq=100
```

Use either:

- a checkpoint folder containing `pretrained_model/`, e.g.
  `outputs/train/my_smolvla/checkpoints/000200`
- or a direct pretrained model folder with `config.json` and `model.safetensors`

## 3) Create task config from template 

From `RoboTwin`:

```bash
bash task_config/create_task_config.sh aloha-agilex_clean_50
```

## 3) Evaluate through RoboTwin

From `RoboTwin/policy/Your_Policy`:

```bash
bash eval.sh \
  click_bell \
  aloha-agilex_clean_50 \
  run1 \
  0 \
  0 \
  "../outputs/train/my_smolvla/checkpoints/000200" \
  "robotwin/click_bell_aloha-agilex_clean_50" \
  "../data/lerobot/robotwin/click_bell_aloha-agilex_clean_50" \
  "cuda" \
  '{"observation.images.front_camera_rgb":"observation.images.camera1","observation.images.head_camera_rgb":"observation.images.camera2","observation.images.left_camera_rgb":"observation.images.camera3"}' \
  "True" \
  "True"
```





Evaluation outputs are written by RoboTwin under `eval_result/...`.
