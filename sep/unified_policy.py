"""Single multimodal context for a worker action and checkpoint decision.

The joint feature comes from one worker forward pass and a bounded image/text
history. It does not use persistent KV state, privileged facts, or future data.
"""
from __future__ import annotations

from typing import Any


def _joint_forward(runtime: Any, image: Any, proprio: Any, instruction: str,
                   wrist_image: Any | None = None,
                   actor_history: dict[str, Any] | None = None,
                   event_type: str = "blocking_checkpoint") -> tuple[Any, Any]:
    """Return the unchanged worker chunk and final worker-prefix feature+event bit."""
    if event_type not in {"progress", "blocking_checkpoint"}:
        raise ValueError("event_type must be progress or blocking_checkpoint")
    import numpy as np
    import torch
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from sep.shared_training import _normalized_proprio, _worker_forward

    dummy_actions = np.zeros((8, 7), dtype=np.float32)
    with torch.inference_mode():
        output, _, labels, prefix_len = _worker_forward(
            runtime, image, wrist_image, _normalized_proprio(runtime, proprio),
            instruction, dummy_actions, actor_history=actor_history)
        patch_count = runtime.model.vision_backbone.get_num_patches() * runtime.num_images + 1
        hidden = output.hidden_states[-1][:, patch_count:-1]
        action_mask = get_current_action_mask(labels[:, 1:]) | get_next_actions_mask(labels[:, 1:])
        selected = hidden[action_mask].reshape(1, 8 * 7, -1).to(torch.bfloat16)
        chunk = runtime.action_head.predict_action(selected).reshape(8, 7).float().cpu()
        feature_index = patch_count + prefix_len - 1
        feature = output.hidden_states[-1][0, feature_index, :].float()
        event_bit = feature.new_tensor([1.0 if event_type == "blocking_checkpoint" else 0.0])
        feature = torch.cat((feature, event_bit), dim=0)
    return chunk, feature


def predict_unified(runtime: Any, image: Any, proprio: Any, instruction: str,
                    wrist_image: Any | None = None,
                    actor_history: dict[str, Any] | None = None,
                    event_type: str = "blocking_checkpoint") -> tuple[Any, dict[str, float]]:
    """Return the worker action chunk and scores from the fitted unified probe."""
    probe = getattr(runtime, "unified_probe", None)
    if probe is None:
        raise ValueError("runtime has no fitted unified_probe")
    from sep.unified_policy import _joint_forward
    from sep.supervisor_probe import score_probe_features
    chunk, feature = _joint_forward(runtime, image, proprio, instruction,
                                    wrist_image=wrist_image,
                                    actor_history=actor_history,
                                    event_type=event_type)
    return chunk, score_probe_features(probe, feature)
