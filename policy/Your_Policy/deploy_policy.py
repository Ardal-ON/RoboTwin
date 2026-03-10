from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.control_utils import predict_action
from lerobot.utils.utils import get_safe_torch_device

DEFAULT_CAMERA_SOURCES = {
    "observation.images.front_camera_rgb": "observation.front_camera.rgb",
    "observation.images.head_camera_rgb": "observation.head_camera.rgb",
    "observation.images.left_camera_rgb": "observation.left_camera.rgb",
}
DEFAULT_STATE_SOURCES = [
    "endpose.left_endpose",
    "endpose.left_gripper",
    "endpose.right_endpose",
    "endpose.right_gripper",
]


def _deep_get(data: dict[str, Any], dotted_path: str) -> Any:
    value: Any = data
    for key in dotted_path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"Missing key path '{dotted_path}' in observation payload.")
        value = value[key]
    return value


def _parse_dict(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{field_name}': {value}") from exc
    raise ValueError(f"Unsupported type for '{field_name}': {type(value)}")


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _parse_state_sources(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        # Support either a single dotted path or JSON list string.
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON list for 'state_sources': {value}") from exc
            if not isinstance(parsed, list) or not all(isinstance(v, str) for v in parsed):
                raise ValueError("state_sources JSON must be a list of strings.")
            return parsed
        return [text]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    raise ValueError(f"Unsupported type for 'state_sources': {type(value)}")


def _resolve_checkpoint_path(raw_path: str) -> str:
    path = Path(raw_path).expanduser()
    if not path.exists():
        # Treat as a potential Hugging Face model id.
        return raw_path

    if path.is_file():
        raise ValueError(f"checkpoint_path must point to a directory or HF model id, got file: {path}")

    required = {"config.json", "model.safetensors"}
    if required.issubset({p.name for p in path.iterdir()}):
        return str(path)

    nested = path / "pretrained_model"
    if nested.is_dir() and required.issubset({p.name for p in nested.iterdir()}):
        return str(nested)

    raise ValueError(
        "checkpoint_path does not contain a LeRobot pretrained model folder. "
        "Expected config.json and model.safetensors in the directory (or in a pretrained_model subdirectory)."
    )


def encode_obs(
    observation: dict[str, Any],
    camera_sources: dict[str, str],
    state_sources: list[str],
) -> dict[str, np.ndarray]:
    obs: dict[str, np.ndarray] = {}

    for target_key, source_path in camera_sources.items():
        image = np.asarray(_deep_get(observation, source_path), dtype=np.uint8)
        if image.ndim != 3:
            raise ValueError(f"Camera '{source_path}' must be HxWxC, got shape {image.shape}")
        obs[target_key] = image

    state_parts: list[np.ndarray] = []
    for source_path in state_sources:
        part = np.asarray(_deep_get(observation, source_path), dtype=np.float32).reshape(-1)
        state_parts.append(part)
    obs["observation.state"] = np.concatenate(state_parts, axis=0)
    return obs


@dataclass
class SmolVLAEvalAdapter:
    policy: SmolVLAPolicy
    preprocessor: Any
    postprocessor: Any
    device: torch.device
    use_amp: bool
    action_type: str
    camera_sources: dict[str, str]
    state_sources: list[str]
    robot_type: str
    expected_action_dim: int | None
    strict_action_dim: bool

    def get_action(self, observation: dict[str, Any], instruction: str) -> list[np.ndarray]:
        frame = encode_obs(
            observation=observation,
            camera_sources=self.camera_sources,
            state_sources=self.state_sources,
        )
        action = predict_action(
            observation=frame,
            policy=self.policy,
            device=self.device,
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
            use_amp=self.use_amp,
            task=instruction,
            robot_type=self.robot_type or None,
        )
        action_np = action.squeeze(0).detach().cpu().numpy()
        if action_np.ndim == 1:
            actions = [action_np]
        elif action_np.ndim == 2:
            actions = [step for step in action_np]
        else:
            raise ValueError(f"Unexpected action tensor rank: {action_np.ndim}")

        if self.expected_action_dim is not None:
            for step_action in actions:
                if int(step_action.shape[-1]) != self.expected_action_dim:
                    message = (
                        f"Action dimension mismatch: got {step_action.shape[-1]}, "
                        f"expected {self.expected_action_dim} for action_type={self.action_type}."
                    )
                    if self.strict_action_dim:
                        raise ValueError(message)
                    print(f"[warn] {message}")
        return actions

    def reset(self) -> None:
        self.policy.reset()


def get_model(usr_args: dict[str, Any]):
    checkpoint_path = usr_args.get("checkpoint_path")
    dataset_repo_id = usr_args.get("dataset_repo_id")
    dataset_root = usr_args.get("dataset_root")
    if not checkpoint_path:
        raise ValueError("Missing required argument: checkpoint_path")
    if not dataset_repo_id:
        raise ValueError("Missing required argument: dataset_repo_id")
    if not dataset_root:
        raise ValueError("Missing required argument: dataset_root")

    policy_device = usr_args.get("policy_device", "cuda")
    use_amp = _parse_bool(usr_args.get("use_amp", False), default=False)
    rename_map = _parse_dict(usr_args.get("rename_map"), "rename_map")
    camera_sources = _parse_dict(usr_args.get("camera_sources"), "camera_sources") or DEFAULT_CAMERA_SOURCES
    state_sources = _parse_state_sources(usr_args.get("state_sources"))
    if not state_sources:
        state_source = usr_args.get("state_source")
        if state_source:
            state_sources = [str(state_source)]
        else:
            state_sources = list(DEFAULT_STATE_SOURCES)
    action_type = usr_args.get("action_type", "qpos")
    robot_type = usr_args.get("robot_type", "")
    strict_action_dim = _parse_bool(usr_args.get("strict_action_dim", True), default=True)

    expected_action_dim: int | None = None
    left_arm_dim = usr_args.get("left_arm_dim")
    right_arm_dim = usr_args.get("right_arm_dim")
    if action_type == "qpos" and left_arm_dim is not None and right_arm_dim is not None:
        expected_action_dim = int(left_arm_dim) + 1 + int(right_arm_dim) + 1

    resolved_checkpoint_path = _resolve_checkpoint_path(str(checkpoint_path))
    device = get_safe_torch_device(policy_device, log=True)
    if use_amp and device.type != "cuda":
        print(f"AMP requested but unavailable for {device}. Disabling AMP.")
        use_amp = False

    policy = SmolVLAPolicy.from_pretrained(resolved_checkpoint_path)
    policy.to(device)
    policy.eval()
    policy.config.device = str(device)

    dataset_meta = LeRobotDatasetMetadata(repo_id=dataset_repo_id, root=dataset_root)
    dataset_stats = dataset_meta.stats

    preprocessor_overrides = {
        "device_processor": {"device": str(device)},
        "rename_observations_processor": {"rename_map": rename_map},
        "normalizer_processor": {
            "stats": dataset_stats,
            "features": {**policy.config.input_features, **policy.config.output_features},
            "norm_map": policy.config.normalization_mapping,
        },
    }
    postprocessor_overrides = {
        "unnormalizer_processor": {
            "stats": dataset_stats,
            "features": policy.config.output_features,
            "norm_map": policy.config.normalization_mapping,
        },
    }

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=resolved_checkpoint_path,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
    )

    return SmolVLAEvalAdapter(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        use_amp=use_amp,
        action_type=action_type,
        camera_sources=camera_sources,
        state_sources=state_sources,
        robot_type=robot_type,
        expected_action_dim=expected_action_dim,
        strict_action_dim=strict_action_dim,
    )


def eval(TASK_ENV, model: SmolVLAEvalAdapter, observation: dict[str, Any]):
    instruction = str(TASK_ENV.get_instruction())
    actions = model.get_action(observation=observation, instruction=instruction)

    for action in actions:
        TASK_ENV.take_action(action, action_type=model.action_type)


def reset_model(model: SmolVLAEvalAdapter):
    model.reset()
