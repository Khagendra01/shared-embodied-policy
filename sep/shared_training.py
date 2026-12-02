"""Shared-core OpenVLA-OFT supervisor/action LoRA training.

The runtime requires the OpenVLA-OFT checkout plus its CUDA dependencies. The
manifest and split helpers are stdlib-only so contracts can be checked locally.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable


ROLES = ("supervisor", "worker", "language_retention")
DECISIONS = {"ACCEPT": "A", "REVISE": "R", "VERIFY": "V", "WAIT": "W"}
ACTION_UNITS = "normalized_dataset"
DEFAULT_NORMALIZATION_KEY = "libero_spatial_no_noops"


def validate_record(record: dict[str, Any], *, base_dir: Path | None = None,
                    expected_normalization_key: str | None = None) -> dict[str, Any]:
    """Validate and normalize one JSONL sample without importing ML libraries."""
    if not isinstance(record, dict):
        raise ValueError("each manifest line must be a JSON object")
    role = record.get("role")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if not isinstance(record.get("episode_id"), str) or not record["episode_id"].strip():
        raise ValueError("episode_id is required and is the leakage-safe split group")
    if not isinstance(record.get("family_id"), str) or not record["family_id"].strip():
        raise ValueError("family_id is required for family-aware split auditing")
    if record.get("split") not in {"train", "dev", "test"}:
        raise ValueError("split must be explicitly train, dev, or test")
    normalized = dict(record)
    if role == "language_retention":
        if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
            raise ValueError("language_retention requires non-empty prompt")
        if not isinstance(record.get("answer"), str) or not record["answer"].strip():
            raise ValueError("language_retention requires non-empty answer")
        return normalized

    if not isinstance(record.get("instruction"), str) or not record["instruction"].strip():
        raise ValueError(f"{role} requires a non-empty instruction")
    image_path = record.get("image_path")
    if not isinstance(image_path, str) or not image_path:
        raise ValueError(f"{role} requires image_path")
    path = Path(image_path)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    if not path.is_file():
        raise ValueError(f"image_path does not exist: {path}")
    normalized["image_path"] = str(path.resolve())
    wrist_path = record.get("wrist_image_path")
    if wrist_path is not None:
        if not isinstance(wrist_path, str) or not wrist_path:
            raise ValueError("wrist_image_path must be a non-empty path when provided")
        wrist = Path(wrist_path)
        if not wrist.is_absolute() and base_dir is not None:
            wrist = base_dir / wrist
        if not wrist.is_file():
            raise ValueError(f"wrist_image_path does not exist: {wrist}")
        normalized["wrist_image_path"] = str(wrist.resolve())
    proprio = _finite_nested(record.get("proprio"), "proprio")
    if not isinstance(proprio, list) or len(proprio) != 8 or any(not isinstance(x, (int, float)) for x in proprio):
        raise ValueError("proprio must contain exactly 8 finite raw values")
    if role == "supervisor":
        if record.get("decision") not in DECISIONS:
            raise ValueError("supervisor decision must be ACCEPT, REVISE, VERIFY, or WAIT")
        if record.get("event_type") not in {"progress", "blocking_checkpoint"}:
            raise ValueError("supervisor event_type must be progress or blocking_checkpoint")
        if "normalized_actions" in record or "raw_controller_actions" in record:
            raise ValueError("supervisor rows cannot include action targets")
    elif role == "worker":
        if record.get("action_source") != "expert":
            raise ValueError("worker rows require action_source='expert'; intervention chunks are excluded")
        if record.get("action_units") != ACTION_UNITS:
            raise ValueError(f"worker action_units must be {ACTION_UNITS!r}; raw actions are rejected")
        key = record.get("normalization_key")
        if not isinstance(key, str) or not key:
            raise ValueError("worker requires normalization_key")
        if expected_normalization_key and key != expected_normalization_key:
            raise ValueError(f"worker normalization_key {key!r} != expected {expected_normalization_key!r}")
        actions = _finite_nested(record.get("normalized_actions"), "normalized_actions")
        if not isinstance(actions, list) or len(actions) != 8 or any(
            not isinstance(row, list) or len(row) != 7 for row in actions
        ):
            raise ValueError("normalized_actions must have shape 8x7")
        if any(not -1.00001 <= float(x) <= 1.00001 for row in actions for x in row):
            raise ValueError("normalized_actions must lie in [-1, 1]")
        normalized["normalized_actions"] = actions
    timestep = record.get("timestep")
    if type(timestep) is not int or timestep < 0:
        raise ValueError("timestep must be a non-negative integer")
    normalized["proprio"] = proprio
    history = record.get("actor_history")
    if history is not None:
        if not isinstance(history, dict):
            raise ValueError("actor_history must be an object")
        if history.get("version") != "actor_window8_v1":
            raise ValueError("actor_history version must be actor_window8_v1")
        offset = history.get("physical_steps_ago")
        if type(offset) is not int or not 0 <= offset <= 8:
            raise ValueError("actor_history physical_steps_ago must be an integer from 0 through 8")
        history = dict(history)
        for key in ("image_path", "wrist_image_path"):
            value = history.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"actor_history requires {key}")
            history_path = Path(value)
            if not history_path.is_absolute() and base_dir is not None:
                history_path = base_dir / history_path
            if not history_path.is_file():
                raise ValueError(f"actor_history {key} does not exist: {history_path}")
            history[key] = str(history_path.resolve())
        history["proprio"] = _finite_nested(history.get("proprio"), "actor_history proprio")
        if len(history["proprio"]) != 8:
            raise ValueError("actor_history proprio must contain exactly 8 finite raw values")
        actions = _finite_nested(history.get("recent_controller_actions"),
                                 "actor_history recent_controller_actions")
        if not isinstance(actions, list) or len(actions) > 8 or any(
                not isinstance(row, list) or len(row) != 7 for row in actions):
            raise ValueError("actor_history recent_controller_actions must have shape up to 8x7")
        if any(not -1.00001 <= float(value) <= 1.00001 for row in actions for value in row):
            raise ValueError("actor_history recent_controller_actions must lie in [-1, 1]")
        history["recent_controller_actions"] = actions
        # Keep serialization on the explicit allowlist owned by the companion helper.
        from sep.actor_history import history_prompt
        history_prompt(record["instruction"], history)
        normalized["actor_history"] = history
    return normalized


def _finite_nested(value: Any, label: str) -> Any:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array")
    def check(item: Any) -> Any:
        if isinstance(item, list):
            return [check(v) for v in item]
        if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise ValueError(f"{label} must contain only finite numbers")
        return float(item)
    return check(value)


def load_manifest(records_path: str | Path, *, expected_normalization_key: str | None = None,
                  validation_workers: int = 1) -> list[dict[str, Any]]:
    if type(validation_workers) is not int or not 1 <= validation_workers <= 32:
        raise ValueError("validation_workers must be an integer from 1 through 32")
    path = Path(records_path)
    entries: list[tuple[int, dict[str, Any] | None, Exception | None]] = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                entries.append((line_no, None, exc))
                continue
            if (isinstance(record, dict) and record.get("role") == "worker" and
                    record.get("action_source") == "intervention"):
                continue
            entries.append((line_no, record, None))

    def validate(record: dict[str, Any]) -> dict[str, Any]:
        return validate_record(record, base_dir=path.parent,
                               expected_normalization_key=expected_normalization_key)

    executor = ThreadPoolExecutor(max_workers=validation_workers) if validation_workers > 1 else None
    futures = [executor.submit(validate, record) if executor is not None else None
               for _, record, parse_error in entries if parse_error is None]
    future_by_entry: dict[int, Any] = {}
    future_index = 0
    for entry_index, (_, _, parse_error) in enumerate(entries):
        if parse_error is None:
            future_by_entry[entry_index] = futures[future_index]
            future_index += 1
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    try:
        for entry_index, (line_no, record, parse_error) in enumerate(entries):
            try:
                if parse_error is not None:
                    raise parse_error
                if executor is None:
                    item = validate(record)  # type: ignore[arg-type]
                else:
                    item = future_by_entry[entry_index].result()
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid manifest record at {path}:{line_no}: {exc}") from exc
            ident = (item["episode_id"], item.get("timestep", -1), item["role"])
            if ident in seen:
                raise ValueError(f"duplicate episode/timestep/role sample: {ident}")
            seen.add(ident)
            result.append(item)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    if not result:
        raise ValueError("manifest contains no records")
    return result


def split_by_episode(records: Iterable[dict[str, Any]], seed: int = 7,
                     validation_fraction: float = 0.2) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Honor collector-supplied splits and verify no episode/family group crosses them."""
    del seed, validation_fraction  # Explicit collector assignment is authoritative.
    records = list(records)
    episode_assignments: dict[str, str] = {}
    family_assignments: dict[str, str] = {}
    for row in records:
        split = row["split"]
        for label, key, assignments in (("episode", row["episode_id"], episode_assignments),
                                         ("family", row["family_id"], family_assignments)):
            if key in assignments and assignments[key] != split:
                raise ValueError(f"{label} group {key!r} crosses explicit splits")
            assignments[key] = split
    return tuple([r for r in records if r["split"] == split]
                 for split in ("train", "dev", "test"))  # type: ignore[return-value]


def _source_balancing_ready(manifest_path: str | Path) -> bool:
    path = Path(manifest_path)
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid training manifest {path}: {exc}") from exc
    replay = manifest.get("on_policy_supervisor_replay", {})
    return isinstance(replay, dict) and replay.get("ready_for_training") is True


class BalancedSupervisorSampler:
    """Round-robin present decision classes, then cycle examples within a class."""

    def __init__(self, rows: list[dict[str, Any]], seed: int = 7, *,
                 balance_sources: bool = False) -> None:
        self.rng = random.Random(seed)
        self.balance_sources = balance_sources
        self.by_decision = {decision: [row for row in rows if row["decision"] == decision]
                            for decision in DECISIONS}
        self.classes = [decision for decision in DECISIONS if self.by_decision[decision]]
        if not self.classes:
            raise ValueError("supervisor sampler requires at least one decision class")
        self.class_position = 0
        self.row_positions = {decision: 0 for decision in self.classes}
        for rows_for_class in self.by_decision.values():
            self.rng.shuffle(rows_for_class)
        self.sample_counts = {decision: 0 for decision in self.classes}
        self.source_sample_counts: dict[str, int] = {}
        self.by_decision_source: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self.sources_by_decision: dict[str, list[str]] = {}
        self.source_positions: dict[str, int] = {}
        self.source_row_positions: dict[tuple[str, str], int] = {}
        if balance_sources:
            grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for row in rows:
                decision = row["decision"]
                source = str(row.get("source", "expert_collection"))
                grouped.setdefault(decision, {}).setdefault(source, []).append(row)
                self.source_sample_counts.setdefault(source, 0)
            self.by_decision_source = grouped
            self.sources_by_decision = {
                decision: sorted(groups) for decision, groups in grouped.items()
            }
            self.source_positions = {decision: 0 for decision in self.classes}
            for decision, groups in grouped.items():
                for source, source_rows in groups.items():
                    self.rng.shuffle(source_rows)
                    self.source_row_positions[(decision, source)] = 0

    @staticmethod
    def _row_id(row: dict[str, Any]) -> tuple[str, int, str]:
        return (row["episode_id"], int(row["timestep"]), row["role"])

    def state_dict(self) -> dict[str, Any]:
        """Capture sampler order/cursors without changing its established policy."""
        state = {
            "balance_sources": self.balance_sources,
            "classes": list(self.classes),
            "class_position": self.class_position,
            "row_positions": dict(self.row_positions),
            "sample_counts": dict(self.sample_counts),
            "source_sample_counts": dict(self.source_sample_counts),
            "rng_state": self.rng.getstate(),
            "by_decision": {key: [self._row_id(row) for row in rows]
                            for key, rows in self.by_decision.items()},
        }
        if self.balance_sources:
            state["by_decision_source"] = {
                decision: {source: [self._row_id(row) for row in rows]
                           for source, rows in groups.items()}
                for decision, groups in self.by_decision_source.items()}
            state["source_positions"] = dict(self.source_positions)
            state["source_row_positions"] = dict(self.source_row_positions)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (not isinstance(state, dict) or state.get("balance_sources") != self.balance_sources or
                state.get("classes") != self.classes):
            raise ValueError("supervisor sampler checkpoint does not match current sampling groups")
        def reorder(rows: list[dict[str, Any]], ids: list[tuple[str, int, str]]) -> list[dict[str, Any]]:
            lookup = {self._row_id(row): row for row in rows}
            if len(lookup) != len(rows) or set(lookup) != set(ids) or len(ids) != len(rows):
                raise ValueError("supervisor sampler checkpoint row order does not match manifest")
            return [lookup[row_id] for row_id in ids]
        if set(state.get("by_decision", {})) != set(self.by_decision):
            raise ValueError("supervisor sampler decision groups differ from checkpoint")
        self.by_decision = {key: reorder(self.by_decision[key], ids)
                            for key, ids in state["by_decision"].items()}
        if self.balance_sources:
            groups = state.get("by_decision_source")
            if not isinstance(groups, dict) or set(groups) != set(self.by_decision_source):
                raise ValueError("supervisor sampler source groups differ from checkpoint")
            self.by_decision_source = {
                decision: {source: reorder(self.by_decision_source[decision][source], ids)
                           for source, ids in source_rows.items()}
                for decision, source_rows in groups.items()}
            self.source_positions = dict(state["source_positions"])
            self.source_row_positions = dict(state["source_row_positions"])
        self.class_position = int(state["class_position"])
        self.row_positions = dict(state["row_positions"])
        self.sample_counts = dict(state["sample_counts"])
        self.source_sample_counts = dict(state["source_sample_counts"])
        self.rng.setstate(state["rng_state"])

    def sample(self) -> dict[str, Any]:
        decision = self.classes[self.class_position]
        self.class_position = (self.class_position + 1) % len(self.classes)
        if self.balance_sources:
            sources = self.sources_by_decision[decision]
            source_position = self.source_positions[decision]
            source = sources[source_position]
            self.source_positions[decision] = (source_position + 1) % len(sources)
            rows = self.by_decision_source[decision][source]
            pos = self.source_row_positions[(decision, source)]
            if pos >= len(rows):
                self.rng.shuffle(rows)
                pos = 0
            row = rows[pos]
            self.source_row_positions[(decision, source)] = pos + 1
            source_key = str(row.get("source", "expert_collection"))
            self.source_sample_counts[source_key] += 1
        else:
            # Keep the historical default sampler sequence and RNG use intact.
            rows = self.by_decision[decision]
            pos = self.row_positions[decision]
            if pos >= len(rows):
                self.rng.shuffle(rows)
                pos = 0
            row = rows[pos]
            self.row_positions[decision] = pos + 1
            source_key = str(row.get("source", "expert_collection"))
            self.source_sample_counts[source_key] = self.source_sample_counts.get(source_key, 0) + 1
        self.sample_counts[decision] += 1
        return row


def _adapter_component(name: str) -> str:
    """Classify a PEFT parameter by its owning model component."""
    lowered = name.lower()
    if "language_model" in lowered and re.search(r"\.layers\.\d+\.", lowered):
        return "language_transformer_blocks"
    if "vision" in lowered or "image_backbone" in lowered:
        return "vision"
    if "projector" in lowered:
        return "projector"
    if "language_model" in lowered:
        return "language_other"
    return "other_model"


def _make_role_weights(active_roles: list[str], language_retention_weight: float,
                       overrides: dict[str, float] | None) -> dict[str, float]:
    if not math.isfinite(float(language_retention_weight)) or language_retention_weight < 0:
        raise ValueError("language_retention_weight must be finite and non-negative")
    weights = {"supervisor": 1.0, "worker": 1.0, "language_retention": language_retention_weight}
    if overrides is not None:
        unknown = set(overrides) - set(ROLES)
        if unknown:
            raise ValueError(f"unknown role weight names: {sorted(unknown)}")
        for role, value in overrides.items():
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"role weight for {role} must be finite and non-negative")
            weights[role] = float(value)
    selected = {role: weights[role] for role in active_roles}
    if not selected or sum(selected.values()) <= 0:
        raise ValueError("at least one active training role must have positive weight")
    return selected


@dataclass
class SharedRuntime:
    model: Any
    processor: Any
    action_head: Any
    proprio_projector: Any
    action_tokenizer: Any
    cfg: Any
    device: Any
    num_images: int
    normalization_key: str
    image_transform: Any
    tokenizer: Any
    supervisor_probe: Any = None
    unified_probe: Any = None


def _load_runtime(checkpoint_path: str, *, device: str = "cuda", lora_path: str | None = None,
                  lora_rank: int = 8, num_images: int = 1, trainable: bool = False) -> SharedRuntime:
    """Load upstream OFT model, L1 head and proprio projector, then one shared LoRA."""
    try:
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from experiments.robot.libero.run_libero_eval import GenerateConfig
        from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector
        from experiments.robot.robot_utils import get_model
        from prismatic.vla.action_tokenizer import ActionTokenizer
    except ImportError as exc:
        raise RuntimeError("OpenVLA-OFT, PEFT, PyTorch, and its runtime dependencies are required") from exc
    if not torch.cuda.is_available() and str(device).startswith("cuda"):
        raise RuntimeError("shared OpenVLA training/inference requires CUDA")
    cfg = GenerateConfig(pretrained_checkpoint=str(checkpoint_path), task_suite_name="libero_spatial",
                         use_l1_regression=True, use_diffusion=False, use_proprio=True,
                         num_images_in_input=num_images, center_crop=True, num_open_loop_steps=8,
                         load_in_8bit=False, load_in_4bit=False, use_wandb=False)
    model = get_model(cfg).to(device)
    processor = get_processor(cfg)
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path, is_trainable=trainable)
    else:
        lora_cfg = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0,
                              target_modules="all-linear", init_lora_weights="gaussian",
                              task_type=TaskType.CAUSAL_LM)
        model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    if trainable:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train(trainable)
    action_head = get_action_head(cfg, model.llm_dim).to(device)
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=8).to(device)
    action_head.train(trainable)
    proprio_projector.train(trainable)
    stats = getattr(model, "norm_stats", None)
    if not stats:
        raise ValueError("checkpoint has no action/proprio norm_stats")
    key = "libero_spatial_no_noops" if "libero_spatial_no_noops" in stats else "libero_spatial"
    if key not in stats:
        raise ValueError(f"checkpoint lacks LIBERO Spatial normalization stats; found {list(stats)}")
    transform = processor.image_processor.apply_transform
    tokenizer = processor.tokenizer
    action_tokenizer = ActionTokenizer(tokenizer)
    return SharedRuntime(model, processor, action_head, proprio_projector, action_tokenizer,
                         cfg, torch.device(device), num_images, key, transform, tokenizer)


def apply_saved_normalization(runtime: SharedRuntime, path: Path, key: str | None = None) -> None:
    stats = json.loads(path.read_text())
    if key is None:
        if len(stats) != 1:
            raise ValueError("Saved normalization must identify one key")
        key = next(iter(stats))
    selected = stats[key]
    for component, size in [("action", 7), ("proprio", 8)]:
        low, high = selected[component]["q01"], selected[component]["q99"]
        if len(low) != size or len(high) != size or any(
                not math.isfinite(float(a)) or not math.isfinite(float(b)) or b <= a
                for a, b in zip(low, high)):
            raise ValueError("Invalid saved normalization bounds")
    runtime.model.norm_stats[key] = selected
    runtime.normalization_key = key


def load_shared(checkpoint_path: str, *, lora_path: str | None = None, device: str = "cuda",
                num_images: int = 1, trainable: bool = False) -> SharedRuntime:
    """Reusable shared-core loader for training and supervisor/worker comparisons."""
    runtime = _load_runtime(checkpoint_path, device=device, lora_path=lora_path,
                            num_images=num_images, trainable=trainable)
    if lora_path:
        import torch
        artifact_dir = Path(lora_path).parent
        if (artifact_dir / "normalization.json").is_file():
            apply_saved_normalization(runtime, artifact_dir / "normalization.json")
        for component, filename in ((runtime.action_head, "action_head.pt"),
                                    (runtime.proprio_projector, "proprio_projector.pt")):
            path = artifact_dir / filename
            if path.is_file():
                component.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        if (artifact_dir / "supervisor_probe.pt").is_file():
            from sep.supervisor_probe import load_supervisor_probe
            runtime.supervisor_probe = load_supervisor_probe(artifact_dir / "supervisor_probe.pt", device)
        if (artifact_dir / "unified_probe.pt").is_file():
            from sep.supervisor_probe import load_supervisor_probe
            runtime.unified_probe = load_supervisor_probe(artifact_dir / "unified_probe.pt", device)
    return runtime


def _prepare_visual(runtime: SharedRuntime, image: Any, wrist_image: Any | None = None,
                    actor_history: dict[str, Any] | None = None) -> Any:
    import torch
    if actor_history is not None and runtime.num_images != 4:
        raise ValueError("actor history requires a four-image checkpoint")
    # The collector writes 224px JPEGs without the deployment-time 90% crop.
    # Reproduce upstream get_vla_action preprocessing before the processor's
    # resize/center-crop transform (whose crop_pct=1.0 makes that crop a no-op).
    from experiments.robot.openvla_utils import center_crop_image
    primary = runtime.image_transform(center_crop_image(image))
    images = [primary]
    if runtime.num_images == 4:
        if not isinstance(actor_history, dict) or not isinstance(actor_history.get("_images"), (tuple, list)):
            raise ValueError("four-image checkpoint requires actor_history with loaded _images")
        past_primary, past_wrist = actor_history["_images"]
        if wrist_image is None:
            raise ValueError("four-image checkpoint requires current wrist image")
        images.append(runtime.image_transform(center_crop_image(wrist_image)))
        images.append(runtime.image_transform(center_crop_image(past_primary)))
        images.append(runtime.image_transform(center_crop_image(past_wrist)))
    elif runtime.num_images > 1:
        if wrist_image is None:
            raise ValueError("checkpoint configured for wrist images but no wrist image was provided")
        images.append(runtime.image_transform(center_crop_image(wrist_image)))
    if runtime.num_images == 1 and wrist_image is not None:
        raise ValueError("wrist image supplied to a single-image checkpoint")
    # Each upstream transform returns fused backbone channels for one view.
    return torch.cat(images, dim=0).unsqueeze(0).to(runtime.device, dtype=torch.bfloat16)


def _normalized_proprio(runtime: SharedRuntime, raw: Any) -> Any:
    import torch
    values = [float(v) for v in raw]
    if len(values) != 8 or not all(math.isfinite(v) for v in values):
        raise ValueError("proprio must contain exactly 8 finite raw values")
    stats = runtime.model.norm_stats[runtime.normalization_key]["proprio"]
    if "q01" not in stats or "q99" not in stats:
        raise ValueError(f"normalization stats {runtime.normalization_key!r} lack proprio q01/q99")
    mask = stats.get("mask", [True] * 8)
    low, high = stats["q01"], stats["q99"]
    normalized = []
    for i, value in enumerate(values):
        if bool(mask[i]):
            normalized.append(0.0 if float(high[i]) == float(low[i]) else
                              max(-1.0, min(1.0, 2 * (value - float(low[i])) /
                                            (float(high[i]) - float(low[i]) + 1e-8) - 1)))
        else:
            normalized.append(value)
    return torch.tensor([normalized], dtype=torch.bfloat16, device=runtime.device)


def _pure_prompt(instruction: str, answer: str | None = None) -> str:
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    builder = PurePromptBuilder("openvla")
    builder.add_turn("human", instruction)
    if answer is not None:
        builder.add_turn("gpt", answer)
    return builder.get_prompt()


def _with_actor_history(instruction: str, actor_history: dict[str, Any] | None) -> str:
    if actor_history is None:
        return instruction
    from sep.actor_history import history_prompt
    text_fields = {key: value for key, value in actor_history.items() if key != "_images"}
    return history_prompt(instruction, text_fields)


def _supervisor_prompt(instruction: str, event_type: str,
                       actor_history: dict[str, Any] | None = None) -> str:
    if event_type not in {"progress", "blocking_checkpoint"}:
        raise ValueError("event_type must be progress or blocking_checkpoint")
    instruction = _with_actor_history(instruction, actor_history)
    return _pure_prompt(f"{instruction}\nEvent type: {event_type}. Choose one supervisory decision: A=ACCEPT, R=REVISE, V=VERIFY, W=WAIT. Reply with one letter.")


def _tokenize(runtime: SharedRuntime, prompt: str) -> tuple[Any, Any, int]:
    import torch
    from prismatic.vla.constants import IGNORE_INDEX
    ids = runtime.tokenizer(prompt, add_special_tokens=True).input_ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=runtime.device)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    return input_ids, labels, len(ids)


def _next_token_ids(runtime: SharedRuntime, prefix: str, answer: str) -> tuple[list[int], list[int]]:
    prefix_ids = runtime.tokenizer(prefix, add_special_tokens=True).input_ids
    full_ids = runtime.tokenizer(prefix + answer, add_special_tokens=True).input_ids
    if full_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("answer text is not prefix-safe under the checkpoint tokenizer")
    targets = full_ids[len(prefix_ids):]
    if not targets:
        raise ValueError("answer text produced no target tokens")
    return prefix_ids, targets


def _model_forward(runtime: SharedRuntime, image: Any | None, wrist_image: Any | None,
                   proprio: Any | None, prompt: str,
                   actor_history: dict[str, Any] | None = None) -> Any:
    import torch
    input_ids, labels, prefix_len = _tokenize(runtime, prompt)
    kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                              "labels": labels, "output_hidden_states": True, "use_cache": False}
    if image is not None:
        kwargs["pixel_values"] = _prepare_visual(runtime, image, wrist_image, actor_history)
        kwargs["proprio"] = proprio
        kwargs["proprio_projector"] = runtime.proprio_projector
    return runtime.model(**kwargs), input_ids, labels, prefix_len


def score_candidates(runtime: SharedRuntime, image: Any, proprio: Any, instruction: str,
                     candidates: dict[str, str], *, event_type: str = "progress",
                     wrist_image: Any | None = None,
                     actor_history: dict[str, Any] | None = None) -> dict[str, float]:
    """Score one-token forced-choice candidates from prefix-only logits (no label in input)."""
    import torch
    prefix = _supervisor_prompt(instruction, event_type, actor_history)
    input_ids, _, _ = _tokenize(runtime, prefix)
    with torch.no_grad():
        output, *_ = _model_forward(runtime, image, wrist_image,
                                    _normalized_proprio(runtime, proprio), prefix, actor_history)
    choice_ids: dict[str, int] = {}
    for name, candidate in candidates.items():
        encoded = runtime.tokenizer(candidate, add_special_tokens=False).input_ids
        if len(encoded) != 1:
            raise ValueError(f"candidate {candidate!r} must be exactly one tokenizer token")
        choice_ids[name] = int(encoded[0])
    if not choice_ids or len(set(choice_ids.values())) != len(choice_ids):
        raise ValueError("candidate tokens must be non-empty and distinct")
    # Candidate labels never enter input_ids: this checkpoint's multimodal
    # attention is bidirectional, so teacher-forced answers would leak.
    # Vision embeddings are inserted after the first language token.
    logits = output.logits[0, -1, list(choice_ids.values())]
    probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
    return {name: float(probs[i]) for i, name in enumerate(choice_ids)}


def score_supervisor(runtime: SharedRuntime, image: Any, proprio: Any, instruction: str,
                     event_type: str = "progress", wrist_image: Any | None = None,
                     actor_history: dict[str, Any] | None = None) -> dict[str, float]:
    """Score decisions with an explicitly saved probe, or original token logits."""
    if runtime.supervisor_probe is not None:
        import torch
        from sep.supervisor_probe import score_probe_features
        with torch.inference_mode():
            output, *_ = _model_forward(runtime, image, wrist_image,
                _normalized_proprio(runtime, proprio),
                _supervisor_prompt(instruction, event_type, actor_history), actor_history)
            return score_probe_features(runtime.supervisor_probe, output.hidden_states[-1][0, -1, :].float())
    return score_candidates(runtime, image, proprio, instruction,
                            {name: token for name, token in DECISIONS.items()},
                            event_type=event_type, wrist_image=wrist_image,
                            actor_history=actor_history)


def predict_worker(runtime: SharedRuntime, image: Any, proprio: Any, instruction: str,
                   wrist_image: Any | None = None,
                   actor_history: dict[str, Any] | None = None) -> Any:
    """Return one normalized 8x7 action chunk from OFT's trained L1 head."""
    import torch
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    import numpy as np
    output, input_ids, labels, _ = _worker_forward(runtime, image, wrist_image,
                                                   _normalized_proprio(runtime, proprio),
                                                   instruction, np.zeros((8, 7), dtype=np.float32),
                                                   actor_history=actor_history)
    count = runtime.model.vision_backbone.get_num_patches() * runtime.num_images + 1
    hidden = output.hidden_states[-1][:, count:-1]
    masks = get_current_action_mask(labels[:, 1:]) | get_next_actions_mask(labels[:, 1:])
    selected = hidden[masks].reshape(1, 8 * 7, -1).to(torch.bfloat16)
    with torch.no_grad():
        return runtime.action_head.predict_action(selected).reshape(8, 7).float().cpu()


def _worker_forward(runtime: SharedRuntime, image: Any, wrist_image: Any | None, proprio: Any,
                    instruction: str, actions: Any,
                    actor_history: dict[str, Any] | None = None) -> tuple[Any, Any, Any, int]:
    import numpy as np
    import torch
    from prismatic.vla.constants import ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, STOP_INDEX
    # Decode-then-tokenize can merge adjacent action tokens under BPE. Preserve
    # the exact upstream ActionTokenizer IDs directly instead of round-tripping
    # them through text; OFT masks these positions using labels and zeroes their
    # input embeddings before its bidirectional multimodal forward pass.
    action_array = np.asarray(actions, dtype=np.float32)
    if action_array.shape != (8, 7) or not np.isfinite(action_array).all():
        raise ValueError("worker actions must be a finite normalized 8x7 array")
    action_ids = (runtime.action_tokenizer.tokenizer.vocab_size -
                  np.digitize(action_array, runtime.action_tokenizer.bins)).reshape(-1).tolist()
    action_ids = [int(token_id) for token_id in action_ids]
    if len(action_ids) != 56 or any(token_id <= ACTION_TOKEN_BEGIN_IDX for token_id in action_ids):
        raise ValueError("OFT ActionTokenizer did not produce 56 action token IDs")
    instruction = _with_actor_history(instruction, actor_history)
    prefix = _pure_prompt(f"What action should the robot take to {instruction.lower()}?")
    prefix_ids = runtime.tokenizer(prefix, add_special_tokens=True).input_ids
    # Match OpenVLA inference's Llama whitespace token after `Out:`. PurePrompt
    # strips trailing whitespace, while training/inference includes token 29871.
    if int(prefix_ids[-1]) != 29871:
        prefix_ids.append(29871)
    target_start = len(prefix_ids)
    full_ids = prefix_ids + action_ids + [STOP_INDEX]
    labels = [IGNORE_INDEX] * len(full_ids)
    labels[target_start:target_start + len(action_ids)] = action_ids
    labels[-1] = STOP_INDEX
    input_tensor = torch.tensor([full_ids], dtype=torch.long, device=runtime.device)
    label_tensor = torch.tensor([labels], dtype=torch.long, device=runtime.device)
    kwargs = {"input_ids": input_tensor, "attention_mask": torch.ones_like(input_tensor),
              "labels": label_tensor, "output_hidden_states": True, "use_cache": False,
              "pixel_values": _prepare_visual(runtime, image, wrist_image, actor_history), "proprio": proprio,
              "proprio_projector": runtime.proprio_projector}
    return runtime.model(**kwargs), input_tensor, label_tensor, len(prefix_ids)


def train_shared(checkpoint_path: str, records_path: str, output_dir: str,
                 steps: int = 100, seed: int = 7, *, learning_rate: float = 1e-4,
                 lora_rank: int = 8, language_retention_weight: float = 0.1,
                 validation_fraction: float = 0.2,
                 role_weights: dict[str, float] | None = None,
                 initial_training_dir: str | None = None,
                 checkpoint_every: int | None = 25,
                 resume_checkpoint: str | None = None,
                 checkpoint_commit=None) -> dict[str, Any]:
    """Train one shared OpenVLA-OFT LoRA from real image/robot manifest samples."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if checkpoint_every is not None and (type(checkpoint_every) is not int or checkpoint_every < 1):
        raise ValueError("checkpoint_every must be a positive integer or None")
    if (not math.isfinite(learning_rate) or learning_rate <= 0 or
            not math.isfinite(language_retention_weight) or language_retention_weight < 0):
        raise ValueError("learning_rate must be positive and retention weight non-negative")
    random.seed(seed)
    records = load_manifest(records_path, validation_workers=8)
    all_roles = {r["role"] for r in records}
    required = {"supervisor", "worker"}
    if not required.issubset(all_roles):
        raise ValueError("training manifest must contain both supervisor and worker rows")
    keys = {r["normalization_key"] for r in records if r["role"] == "worker"}
    if len(keys) != 1:
        raise ValueError("all worker rows must use one explicit normalization_key")
    normalization_key = next(iter(keys))
    train_rows, dev_rows, test_rows = split_by_episode(records, seed, validation_fraction)
    train_by_role = {role: [r for r in train_rows if r["role"] == role] for role in all_roles}
    valid_by_role = {role: [r for r in dev_rows if r["role"] == role] for role in all_roles}
    test_by_role = {role: [r for r in test_rows if r["role"] == role] for role in all_roles}
    for role in required:
        if not train_by_role.get(role) or not valid_by_role.get(role):
            raise ValueError(f"explicit splits must leave train and dev examples for role {role}")
        if not test_by_role.get(role):
            raise ValueError(f"explicit splits must leave test examples for role {role}")
    if "language_retention" in all_roles and not train_by_role.get("language_retention"):
        raise ValueError("language_retention needs training examples")
    visual_rows = [r for r in records if r["role"] != "language_retention"]
    history_flags = [r.get("actor_history") is not None for r in visual_rows]
    if any(history_flags) and not all(history_flags):
        raise ValueError("visual supervisor/worker rows must either all include actor_history or none")
    use_actor_history = bool(history_flags and all(history_flags))
    num_images = (4 if use_actor_history else
                  2 if any(r.get("wrist_image_path") for r in visual_rows) else 1)
    import torch
    import numpy as np
    torch.manual_seed(seed)
    np.random.seed(seed)
    if initial_training_dir:
        runtime = load_shared(checkpoint_path, lora_path=str(Path(initial_training_dir) / "shared_adapter"),
                              num_images=num_images, trainable=True)
    else:
        runtime = _load_runtime(checkpoint_path, lora_rank=lora_rank, num_images=num_images, trainable=True)
    normalization_path = Path(records_path).parent / "normalization.json"
    if normalization_path.is_file():
        apply_saved_normalization(runtime, normalization_path, normalization_key)
    if normalization_key not in runtime.model.norm_stats:
        raise ValueError(f"manifest normalization_key {normalization_key!r} missing from checkpoint norm_stats")
    if normalization_key != runtime.normalization_key:
        runtime.normalization_key = normalization_key
    try:
        import torch
        from PIL import Image
        from prismatic.vla.constants import IGNORE_INDEX, NUM_ACTIONS_CHUNK, ACTION_DIM
        from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    except ImportError as exc:
        raise RuntimeError("Pillow and upstream OpenVLA-OFT training dependencies are required") from exc

    model = runtime.model
    core_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    if not core_params:
        raise RuntimeError("shared LoRA adapter has no trainable core parameters")
    for p in model.parameters():
        if "lora_" not in getattr(p, "_shared_name", ""):
            pass
    params, seen = [], set()
    for module in (model, runtime.action_head, runtime.proprio_projector):
        for p in module.parameters():
            if p.requires_grad and id(p) not in seen:
                params.append(p)
                seen.add(id(p))
    optimizer = torch.optim.AdamW(params, lr=learning_rate)
    active_roles = [r for r in ROLES if train_by_role.get(r)]
    effective_role_weights = _make_role_weights(active_roles, language_retention_weight, role_weights)
    weight_sum = sum(effective_role_weights.values())
    rng = random.Random(seed)
    role_positions = {role: 0 for role in active_roles}
    train_losses: dict[str, list[float]] = {r: [] for r in active_roles}
    grad_norms: dict[str, list[float]] = {r: [] for r in active_roles}
    lm_grad_norms: dict[str, list[float]] = {r: [] for r in active_roles}
    lm_block_grad_norms: dict[str, dict[str, list[float]]] = {r: {} for r in active_roles}
    lm_nonzero_blocks: dict[str, set[str]] = {r: set() for r in active_roles}
    source_balancing_enabled = _source_balancing_ready(Path(records_path).parent / "manifest.json")
    supervisor_sampler = (BalancedSupervisorSampler(train_by_role["supervisor"], seed,
                                                    balance_sources=source_balancing_enabled)
                          if train_by_role.get("supervisor") else None)
    supervisor_sample_counts = ({decision: 0 for decision in supervisor_sampler.classes}
                                if supervisor_sampler else {})
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    def pick(role: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if role == "supervisor" and supervisor_sampler is not None:
            row = supervisor_sampler.sample()
            supervisor_sample_counts[row["decision"]] += 1
            return row
        rng.shuffle(rows) if role_positions[role] == 0 else None
        row = rows[role_positions[role] % len(rows)]
        role_positions[role] += 1
        return row

    def image_of(path: str) -> Any:
        return Image.open(path).convert("RGB")

    def compute(row: dict[str, Any]) -> Any:
        role = row["role"]
        if role == "language_retention":
            prefix = _pure_prompt(row["prompt"])
            prefix_ids, target_ids = _next_token_ids(runtime, prefix, row["answer"])
            # Unbiased one-token next-token sample; each forward sees only past gold tokens.
            target_index = rng.randrange(len(target_ids))
            input_ids = torch.tensor([prefix_ids + target_ids[:target_index]], dtype=torch.long,
                                     device=runtime.device)
            labels = torch.full_like(input_ids, IGNORE_INDEX)
            output = runtime.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                   labels=labels, use_cache=False)
            return torch.nn.functional.cross_entropy(
                output.logits[:, -1, :].float(),
                torch.tensor([target_ids[target_index]], device=runtime.device))
        image = image_of(row["image_path"])
        wrist = image_of(row["wrist_image_path"]) if row.get("wrist_image_path") else None
        history = None
        if row.get("actor_history") is not None:
            history = dict(row["actor_history"])
            history["_images"] = (image_of(history["image_path"]),
                                  image_of(history["wrist_image_path"]))
        prop = _normalized_proprio(runtime, row["proprio"])
        if role == "supervisor":
            letter = DECISIONS[row["decision"]]
            prompt = _supervisor_prompt(row["instruction"], row["event_type"], history)
            output, _, _, _ = _model_forward(runtime, image, wrist, prop, prompt, history)
            target = runtime.tokenizer(letter, add_special_tokens=False).input_ids
            if len(target) != 1:
                raise ValueError(f"supervisor decision token {letter!r} is not a single token")
            patch_count = runtime.model.vision_backbone.get_num_patches() * runtime.num_images + 1
            next_logits = output.logits[:, patch_count + output.logits.shape[1] - patch_count - 1, :]
            return torch.nn.functional.cross_entropy(next_logits.float(),
                                                       torch.tensor(target, device=runtime.device))
        actions = row["normalized_actions"]
        output, input_ids, labels, _ = _worker_forward(runtime, image, wrist, prop,
                                                       row["instruction"], actions,
                                                       actor_history=history)
        hidden = output.hidden_states[-1]
        num_patches = runtime.model.vision_backbone.get_num_patches() * runtime.num_images + 1
        text_hidden = hidden[:, num_patches:-1]
        gt_ids = labels[:, 1:]
        action_mask = get_current_action_mask(gt_ids) | get_next_actions_mask(gt_ids)
        selected = text_hidden[action_mask].reshape(1, NUM_ACTIONS_CHUNK * ACTION_DIM, -1).to(torch.bfloat16)
        target = torch.tensor([actions], dtype=torch.bfloat16, device=runtime.device)
        prediction = runtime.action_head.predict_action(selected).reshape(1, NUM_ACTIONS_CHUNK, ACTION_DIM)
        return torch.nn.functional.l1_loss(prediction, target)

    lm_core_named = [(name, p) for name, p in model.named_parameters()
                     if p.requires_grad and "lora_" in name and
                     "language_model" in name and re.search(r"\.layers\.\d+\.", name)]
    if not lm_core_named:
        raise RuntimeError("no trainable language-model transformer-block LoRA parameters found")
    lm_core_params = [p for _, p in lm_core_named]
    lm_blocks: dict[str, list[Any]] = {}
    for name, parameter in lm_core_named:
        match = re.search(r"\.layers\.(\d+)\.", name)
        assert match is not None
        lm_blocks.setdefault(match.group(1), []).append(parameter)
    role_parameter_id_sets = {role: frozenset(id(p) for p in lm_core_params) for role in active_roles}
    if len(set(role_parameter_id_sets.values())) != 1:
        raise RuntimeError("training roles do not share identical transformer LoRA parameter objects")
    adapter_component_counts = {component: 0 for component in
                                ("language_transformer_blocks", "language_other", "vision", "projector", "other_model")}
    adapter_component_trainable_params = dict(adapter_component_counts)
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            component = _adapter_component(name)
            adapter_component_counts[component] += 1
            if parameter.requires_grad:
                adapter_component_trainable_params[component] += parameter.numel()
    trainable_parameter_counts = {
        "model": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "action_head": sum(p.numel() for p in runtime.action_head.parameters() if p.requires_grad),
        "proprio_projector": sum(p.numel() for p in runtime.proprio_projector.parameters() if p.requires_grad),
        "optimizer_unique": sum(p.numel() for p in params),
    }

    (output_path / "normalization.json").write_text(json.dumps(
        {runtime.normalization_key: runtime.model.norm_stats[runtime.normalization_key]}, indent=2))
    torch.save(runtime.action_head.state_dict(), output_path / "base_action_head.pt")
    torch.save(runtime.proprio_projector.state_dict(), output_path / "base_proprio_projector.pt")
    # Held-out role losses are measured before and after training with dropout disabled.
    def evaluate(rows_by_role: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
        model.eval()
        runtime.action_head.eval()
        runtime.proprio_projector.eval()
        result = {}
        with torch.no_grad():
            for role in active_roles:
                rows = rows_by_role.get(role, [])
                if rows:
                    result[role] = sum(float(compute(row).float().item()) for row in rows) / len(rows)
        model.train()
        runtime.action_head.train()
        runtime.proprio_projector.train()
        return result

    from sep.training_resume import (capture_rng_state, file_sha256, load_checkpoint,
                                     restore_rng_state, save_checkpoint)
    resume_metadata = {
        "records_sha256": file_sha256(records_path),
        "training_module_sha256": file_sha256(__file__),
        "resume_helper_sha256": file_sha256(Path(__file__).with_name("training_resume.py")),
        "checkpoint_path": str(checkpoint_path),
        "initial_training_dir": initial_training_dir,
        "lora_rank": lora_rank,
        "seed": seed,
        "learning_rate": float(learning_rate),
        "effective_role_weights": effective_role_weights,
        "target_steps": steps,
        "num_images": num_images,
        "normalization_key": normalization_key,
        "normalization_sidecar_sha256": (file_sha256(normalization_path)
                                         if normalization_path.is_file() else None),
    }

    def row_key(row: dict[str, Any]) -> tuple[str, int, str]:
        return row["episode_id"], int(row["timestep"]), row["role"]

    start_step = 0
    prior_training_wall_seconds = 0.0
    step_durations: list[float] = []
    if resume_checkpoint:
        checkpoint_dir, _, resume_state = load_checkpoint(resume_checkpoint, resume_metadata,
                                                          torch_module=torch)
        checkpoint_step = resume_state["completed_updates"]
        if checkpoint_step > steps:
            raise ValueError("resume checkpoint has more updates than requested target_steps")
        current_params = {name: parameter for name, parameter in model.named_parameters()
                          if parameter.requires_grad}
        saved_params = resume_state.get("trainable_model_state", {})
        if set(current_params) != set(saved_params):
            raise ValueError("resume checkpoint trainable model parameters do not match runtime")
        with torch.no_grad():
            for name, parameter in current_params.items():
                parameter.copy_(saved_params[name].to(device=parameter.device, dtype=parameter.dtype))
        runtime.action_head.load_state_dict(resume_state["action_head_state"])
        runtime.proprio_projector.load_state_dict(resume_state["proprio_projector_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])

        saved_orders = resume_state.get("train_by_role_order", {})
        if set(saved_orders) != set(train_by_role):
            raise ValueError("resume checkpoint training role groups do not match manifest")
        for role, ids in saved_orders.items():
            lookup = {row_key(row): row for row in train_by_role[role]}
            if (len(lookup) != len(train_by_role[role]) or len(ids) != len(train_by_role[role]) or
                    set(lookup) != set(ids)):
                raise ValueError(f"resume checkpoint {role} row order does not match manifest")
            train_by_role[role][:] = [lookup[key] for key in ids]
        role_positions = dict(resume_state["role_positions"])
        if set(role_positions) != set(active_roles):
            raise ValueError("resume checkpoint role cursors do not match active roles")
        if supervisor_sampler is not None:
            supervisor_sampler.load_state_dict(resume_state["supervisor_sampler"])
        elif resume_state.get("supervisor_sampler") is not None:
            raise ValueError("resume checkpoint has an unexpected supervisor sampler")
        supervisor_sample_counts = dict(resume_state["supervisor_sample_counts"])
        train_losses = resume_state["train_losses"]
        grad_norms = resume_state["grad_norms"]
        lm_grad_norms = resume_state["lm_grad_norms"]
        lm_block_grad_norms = resume_state["lm_block_grad_norms"]
        lm_nonzero_blocks = resume_state["lm_nonzero_blocks"]
        step_durations = resume_state["step_durations"]
        prior_training_wall_seconds = float(resume_state["training_wall_seconds"])
        heldout_before = resume_state["heldout_before"]
        test_before = resume_state["test_before"]
        start_step = checkpoint_step
        if len(step_durations) != start_step:
            raise ValueError("resume checkpoint optimizer-step duration count is inconsistent")
        model.train()
        runtime.action_head.train()
        runtime.proprio_projector.train()
        # Restoring RNG is deliberately last: setup/model loading must not shift
        # the next sample, retention token, dropout mask, or CUDA random stream.
        restore_rng_state(resume_state["rng_state"], local_rng=rng,
                          sampler=supervisor_sampler, torch_module=torch, numpy_module=np)
        print(f"resuming shared training at update {start_step}/{steps} from {checkpoint_dir}", flush=True)
    else:
        heldout_before = evaluate(valid_by_role)
        test_before = evaluate(test_by_role)
    if runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime.device)
    train_started = time.perf_counter()
    for step in range(start_step, steps):
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for role in active_roles:
            if effective_role_weights[role] <= 0:
                continue
            row = pick(role, train_by_role[role])
            loss = compute(row)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite {role} loss at step {step}")
            scaled = loss * (effective_role_weights[role] / weight_sum)
            # Snapshot current shared-core grads so each role's incremental norm is auditable.
            before = [p.grad.detach().clone() if p.grad is not None else None for p in core_params]
            before_lm = [p.grad.detach().clone() if p.grad is not None else None for p in lm_core_params]
            scaled.backward()
            delta_sq = torch.zeros((), device=runtime.device)
            for p, old in zip(core_params, before):
                if p.grad is not None:
                    delta = p.grad.detach() if old is None else p.grad.detach() - old
                    delta_sq += delta.float().pow(2).sum()
            grad_norms[role].append(float(delta_sq.sqrt().item()))
            lm_delta_sq = torch.zeros((), device=runtime.device)
            lm_by_id = {id(p): i for i, p in enumerate(lm_core_params)}
            block_delta_sq = {block: torch.zeros((), device=runtime.device) for block in lm_blocks}
            for name, parameter in lm_core_named:
                idx = lm_by_id[id(parameter)]
                old = before_lm[idx]
                if parameter.grad is not None:
                    delta = parameter.grad.detach() if old is None else parameter.grad.detach() - old
                    sq = delta.float().pow(2).sum()
                    lm_delta_sq += sq
                    block = re.search(r"\.layers\.(\d+)\.", name).group(1)
                    block_delta_sq[block] += sq
            lm_norm = float(lm_delta_sq.sqrt().item())
            lm_grad_norms[role].append(lm_norm)
            for block, sq in block_delta_sq.items():
                block_norm = float(sq.sqrt().item())
                lm_block_grad_norms[role].setdefault(block, []).append(block_norm)
                if block_norm > 0:
                    lm_nonzero_blocks[role].add(block)
            train_losses[role].append(float(loss.detach().float().item()))
        optimizer.step()
        step_durations.append(time.perf_counter() - step_started)
        completed_updates = step + 1
        if checkpoint_every is not None and (completed_updates % checkpoint_every == 0 or
                                              completed_updates == steps):
            rng_state = capture_rng_state(local_rng=rng, sampler=supervisor_sampler,
                                          torch_module=torch, numpy_module=np)
            train_state = {
                "optimizer_state": optimizer.state_dict(),
                "trainable_model_state": {name: parameter.detach().cpu().clone()
                    for name, parameter in model.named_parameters() if parameter.requires_grad},
                "action_head_state": {name: value.detach().cpu().clone()
                    for name, value in runtime.action_head.state_dict().items()},
                "proprio_projector_state": {name: value.detach().cpu().clone()
                    for name, value in runtime.proprio_projector.state_dict().items()},
                "rng_state": rng_state,
                "supervisor_sampler": (supervisor_sampler.state_dict() if supervisor_sampler else None),
                "train_by_role_order": {role: [row_key(row) for row in rows]
                                         for role, rows in train_by_role.items()},
                "role_positions": dict(role_positions),
                "supervisor_sample_counts": dict(supervisor_sample_counts),
                "train_losses": train_losses,
                "grad_norms": grad_norms,
                "lm_grad_norms": lm_grad_norms,
                "lm_block_grad_norms": lm_block_grad_norms,
                "lm_nonzero_blocks": lm_nonzero_blocks,
                "step_durations": step_durations,
                "training_wall_seconds": prior_training_wall_seconds + (time.perf_counter() - train_started),
                "heldout_before": heldout_before,
                "test_before": test_before,
            }
            save_checkpoint(output_path / "resume", completed_updates, resume_metadata, train_state,
                model=model, action_head=runtime.action_head,
                proprio_projector=runtime.proprio_projector,
                normalization={runtime.normalization_key:
                    runtime.model.norm_stats[runtime.normalization_key]},
                checkpoint_commit=checkpoint_commit)
        if step == 0 or (step + 1) % 10 == 0:
            print(f"shared step {step + 1}/{steps}: " +
                  ", ".join(f"{role}={train_losses[role][-1]:.5f}" for role in active_roles
                            if train_losses[role]), flush=True)
    training_wall_seconds = prior_training_wall_seconds + (time.perf_counter() - train_started)
    cuda_peak_allocated_bytes = (int(torch.cuda.max_memory_allocated(runtime.device))
                                 if runtime.device.type == "cuda" else None)
    heldout_after = evaluate(valid_by_role)
    test_after = evaluate(test_by_role)

    # Verify shared ownership and optimizer de-duplication before serialization.
    adapter_ids = [id(p) for p in core_params]
    if len(adapter_ids) != len(set(adapter_ids)) or not set(adapter_ids).issubset(seen):
        raise RuntimeError("shared-core adapter parameter identity/optimizer audit failed")
    if len(params) != len({id(p) for p in params}):
        raise RuntimeError("optimizer contains duplicated parameter objects")
    positive_core_roles = [role for role in ("supervisor", "worker")
                           if role in effective_role_weights and effective_role_weights[role] > 0]
    missing_lm_roles = [role for role in positive_core_roles if not lm_nonzero_blocks[role]]
    if missing_lm_roles:
        raise RuntimeError(f"positive-weight roles have no transformer-block LoRA gradients: {missing_lm_roles}")
    adapter_dir = output_path / "shared_adapter"
    adapter_dir.mkdir(exist_ok=True)
    model.save_pretrained(adapter_dir)
    torch.save(runtime.action_head.state_dict(), output_path / "action_head.pt")
    torch.save(runtime.proprio_projector.state_dict(), output_path / "proprio_projector.pt")
    torch.save({"optimizer": optimizer.state_dict(), "step": steps, "seed": seed},
               output_path / "optimizer_state.pt")
    confusion = {name: {pred: 0 for pred in DECISIONS} for name in DECISIONS}
    model.eval()
    with torch.no_grad():
        for row in test_by_role.get("supervisor", []):
            image = image_of(row["image_path"])
            wrist = image_of(row["wrist_image_path"]) if row.get("wrist_image_path") else None
            history = None
            if row.get("actor_history") is not None:
                history = dict(row["actor_history"])
                history["_images"] = (image_of(history["image_path"]),
                                      image_of(history["wrist_image_path"]))
            scores = score_supervisor(runtime, image, row["proprio"], row["instruction"],
                                      row["event_type"], wrist, actor_history=history)
            predicted = max(scores, key=scores.get)
            confusion[row["decision"]][predicted] += 1
    model.train()
    role_grad_summary = {r: {"mean_norm": sum(v) / len(v) if v else 0.0,
                             "nonzero_steps": sum(x > 0 for x in v),
                             "norms_by_step": v} for r, v in grad_norms.items()}
    lm_grad_summary = {
        role: {"mean_norm": sum(values) / len(values) if values else 0.0,
               "nonzero_steps": sum(value > 0 for value in values),
               "norms_by_step": values,
               "nonzero_transformer_blocks": sorted(lm_nonzero_blocks[role]),
               "transformer_block_coverage": len(lm_nonzero_blocks[role]) / len(lm_blocks),
               "mean_norm_by_block": {
                   block: sum(block_values) / len(block_values)
                   for block, block_values in lm_block_grad_norms[role].items() if block_values},
               "nonzero_steps_by_block": {
                   block: sum(value > 0 for value in block_values)
                   for block, block_values in lm_block_grad_norms[role].items()},
               "norms_by_step_by_block": lm_block_grad_norms[role]}
        for role, values in lm_grad_norms.items()}
    report = {
        "checkpoint_path": str(checkpoint_path), "records_path": str(records_path),
        "steps": steps, "seed": seed, "lora_rank": lora_rank, "learning_rate": learning_rate,
        "normalization_key": normalization_key, "action_units": ACTION_UNITS,
        "gpu_name": torch.cuda.get_device_name(runtime.device),
        "num_images": num_images,
        "actor_history_version": "actor_window8_v1" if use_actor_history else None,
        "initial_training_dir": initial_training_dir,
        "optimizer_initialization": "fresh for this training stage",
        "random_seeds": {"python": seed, "numpy": seed, "torch": seed},
        "proprio_input_units": "raw; transformed using the artifact's saved normalization bounds",
        "roles": active_roles,
        "role_weights_per_update": {r: effective_role_weights[r] / weight_sum for r in active_roles},
        "role_weights_override": role_weights,
        "train_sample_counts": {r: len(train_by_role[r]) for r in active_roles},
        "heldout_sample_counts": {r: len(valid_by_role[r]) for r in active_roles},
        "train_loss_mean": {r: sum(v) / len(v) if v else None for r, v in train_losses.items()},
        "training_samples_seen": {r: len(v) for r, v in train_losses.items()},
        "heldout_loss_before": heldout_before, "heldout_loss_after": heldout_after,
        "test_loss_before": test_before, "test_loss_after": test_after,
        "supervisor_test_confusion": confusion,
        "core_gradient_norms_by_role": role_grad_summary,
        "language_transformer_block_gradient_norms_by_role": lm_grad_summary,
        "transformer_adapter_parameter_audit": {
            "layer_count": len(lm_blocks), "layer_ids": sorted(lm_blocks, key=int),
            "same_transformer_parameter_ids_for_all_roles": True,
            "positive_weight_core_roles_with_transformer_gradient": positive_core_roles,
            "nonzero_transformer_blocks_by_role": {
                role: sorted(lm_nonzero_blocks[role]) for role in active_roles},
            "adapter_parameter_counts_by_component": adapter_component_counts,
            "trainable_adapter_parameter_counts_by_component": adapter_component_trainable_params,
            "trainable_parameter_counts_by_component": trainable_parameter_counts},
        "supervisor_sampling": {
            "strategy": ("round_robin_present_decision_classes_then_equal_source_groups"
                         if source_balancing_enabled else "round_robin_present_decision_classes"),
            "balance_sources": source_balancing_enabled,
            "sampled_counts": supervisor_sample_counts,
            "source_sampled_counts": (supervisor_sampler.source_sample_counts
                                       if supervisor_sampler else {})},
        "training_runtime": {"wall_seconds": training_wall_seconds,
                             "optimizer_step_seconds": step_durations,
                             "mean_step_seconds": sum(step_durations) / len(step_durations),
                             "peak_cuda_allocated_bytes": cuda_peak_allocated_bytes},
        "shared_parameter_identity": {"adapter_parameter_count": len(core_params),
                                      "same_model_object_for_all_roles": True,
                                      "optimizer_unique_parameter_count": len(params),
                                      "optimizer_deduplicated_by_identity": True},
        "retention_checks": {"frozen_base_params": sum(not p.requires_grad for p in model.parameters()),
                             "positive_weight_core_roles_have_transformer_gradient": all(
                                 bool(lm_nonzero_blocks.get(r)) for r in positive_core_roles),
                             "heldout_role_losses_finite": all(math.isfinite(v) for v in heldout_after.values())},
        "artifacts": {"adapter": str(adapter_dir), "action_head": str(output_path / "action_head.pt"),
                      "proprio_projector": str(output_path / "proprio_projector.pt"),
                      "optimizer": str(output_path / "optimizer_state.pt"),
                      "base_action_head": str(output_path / "base_action_head.pt"),
                      "base_proprio_projector": str(output_path / "base_proprio_projector.pt")},
        "memory_expectation": "Batch-1 two-image pilots measured about18 GB allocated; 24 GB A10 fallback enabled. Reprofile larger contexts or batches.",
    }
    (output_path / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


__all__ = ["train_shared", "load_shared", "score_supervisor", "predict_worker",
           "validate_record", "load_manifest", "split_by_episode", "SharedRuntime"]
