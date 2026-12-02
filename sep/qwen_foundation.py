"""Frozen Qwen3-VL foundation-model diagnostic on rendered-frame records.

This is a prompted foundation-model evaluation, not robot control or a transfer claim.
"""
from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
IMAGE_SIZE = 256
_SUPPORTED_MODEL_IDS = {MODEL_ID, "Qwen/Qwen3-VL-4B-Instruct"}
_PINNED_DEPENDENCIES = {
    "torch": "2.8.0", "torchvision": "0.23.0", "transformers": "4.57.3",
    "accelerate": "1.11.0", "huggingface-hub": "0.36.0",
    "Pillow": "11.3.0", "numpy": "2.2.6",
}


def _progress_settings(*, model_id: str, model_revision: str, records_sha256: str,
                       answer_style: str, generation_token_limit: int,
                       prompt_controls: bool, groups: dict) -> dict:
    """Stable identity for resuming only the same deterministic evaluation."""
    selected = {name: [{"record_id": row["record_id"],
                        "label": row["targets"]["answer"],
                        "instruction": row["actor_inputs"]["instruction"]}
                       for row in rows] for name, rows in groups.items()}
    return {"model_id": model_id, "model_revision": model_revision,
            "records_sha256": records_sha256, "answer_style": answer_style,
            "generation_token_limit": generation_token_limit,
            "prompt_controls": bool(prompt_controls), "selected_rows": selected}


def _validate_partial_progress(progress: dict, settings: dict, groups: dict) -> dict:
    """Validate resume identity and return only complete real/blank row pairs."""
    if not isinstance(progress, dict) or progress.get("kind") != "frozen_qwen3_vl_partial_progress":
        raise ValueError("resume file is not a Qwen foundation partial-progress file")
    if progress.get("settings") != settings:
        raise ValueError("partial-progress identity/settings do not match this evaluation")
    saved_groups = progress.get("groups")
    if not isinstance(saved_groups, dict) or set(saved_groups) - set(groups):
        raise ValueError("partial-progress groups do not match this evaluation")
    reusable = {}
    expected_by_group = {name: {row["record_id"]: row for row in rows}
                         for name, rows in groups.items()}
    for name, group_progress in saved_groups.items():
        saved_rows = group_progress.get("rows") if isinstance(group_progress, dict) else None
        if not isinstance(saved_rows, list):
            raise ValueError(f"invalid partial-progress rows for group {name}")
        reusable[name] = []
        seen = set()
        for saved in saved_rows:
            if not isinstance(saved, dict):
                raise ValueError(f"invalid partial-progress row in group {name}")
            rid = saved.get("record_id")
            expected = expected_by_group[name].get(rid)
            if expected is None or rid in seen:
                raise ValueError(f"unexpected or duplicate partial-progress record {rid!r}")
            if saved.get("label") != expected["targets"]["answer"] or saved.get("instruction") != expected["actor_inputs"]["instruction"]:
                raise ValueError(f"partial-progress label/instruction mismatch for {rid}")
            seen.add(rid)
            real, blank = saved.get("real"), saved.get("blank")
            score_fields = {"generated_text", "generated_choice", "generated_tokens",
                            "forced_available", "forced_choice"}
            if (not isinstance(real, dict) or not isinstance(blank, dict) or
                    not score_fields.issubset(real) or not score_fields.issubset(blank)):
                continue
            required = {"generated_correct", "blank_generated_correct", "prediction", "correct",
                        "blank_prediction", "blank_correct", "forced_available"}
            if not required.issubset(saved):
                continue
            reusable[name].append(saved)
    return reusable


def _atomic_write_partial_progress(path: str | Path, progress: dict, progress_commit=None) -> None:
    """Atomically persist partial progress, then notify a backing-volume committer."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent,
                                         prefix=destination.name + ".", suffix=".tmp",
                                         delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(progress, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    if progress_commit is not None:
        progress_commit()


def validate_model_provenance(provenance: dict) -> dict:
    """Validate one of the intentionally supported, pinned public model locks."""
    if not isinstance(provenance, dict):
        raise ValueError("model lock must be an object")
    model_id = provenance.get("model_id")
    if model_id not in _SUPPORTED_MODEL_IDS:
        raise ValueError("model lock must select the frozen Qwen3-VL 2B or 4B Instruct model")
    revision = provenance.get("revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("model lock revision must be a full immutable Hugging Face commit")
    if provenance.get("license") != "apache-2.0" or provenance.get("gated") is not False:
        raise ValueError("model lock must identify a public Apache-2.0 model")
    if provenance.get("source") != f"https://huggingface.co/{model_id}":
        raise ValueError("model lock source must be the canonical Hugging Face model URL")
    if provenance.get("dependencies") != _PINNED_DEPENDENCIES:
        raise ValueError("model lock dependencies must match the frozen evaluation environment")
    model_config = provenance.get("model_config")
    if model_config is not None:
        expected = {"architectures": ["Qwen3VLForConditionalGeneration"],
                    "model_type": "qwen3_vl", "parameter_count_bf16": 4437815808,
                    "text_hidden_size": 2560, "text_layers": 36,
                    "vision_hidden_size": 1024, "vision_layers": 24,
                    "vision_patch_size": 16, "max_position_embeddings": 262144}
        if model_id != "Qwen/Qwen3-VL-4B-Instruct" or model_config != expected:
            raise ValueError("4B model config metadata differs from the audited pinned revision")
    return provenance


def native_pixel_frame(width: int, height: int, size: int = IMAGE_SIZE) -> dict:
    """Describe whole-image square resize using pixel-center coordinates."""
    if min(width, height, size) < 2:
        raise ValueError("image dimensions and model size must be at least 2")
    sx, sy = size / width, size / height
    return {
        "raw_frame": {"width_px": width, "height_px": height,
                      "coordinate_origin": "top_left", "pixel_coordinates": "continuous_centroid"},
        "model_input_frame": {"width_px": size, "height_px": size, "coordinate_origin": "top_left"},
        "transform": {"kind": "whole_image_resize_pixel_center", "crop_area_fraction": 1.0,
                      "crop_side_fraction": 1.0, "raw_to_model": {
                          "u_model_px": {"scale": sx, "offset": 0.5 * sx - 0.5},
                          "v_model_px": {"scale": sy, "offset": 0.5 * sy - 0.5}}},
    }


def balanced_select(rows: list[dict], count: int, *, label_key: str = "answer") -> list[dict]:
    """Select a deterministic label-balanced sample; never use model accuracy."""
    if count <= 0 or count % 2:
        raise ValueError("balanced sample count must be a positive even number")
    buckets = {label: sorted((r for r in rows if r["targets"][label_key] == label),
                             key=lambda r: r["record_id"]) for label in ("A", "B")}
    each = count // 2
    if any(len(bucket) < each for bucket in buckets.values()):
        raise ValueError(f"need at least {each} examples for each label")
    return sorted(buckets["A"][:each] + buckets["B"][:each], key=lambda r: r["record_id"])


def _image_paths(row: dict) -> list[str]:
    return list(row["actor_inputs"].get("images", []))


def _device_frame_rows(rows: list[dict], originals: dict[str, dict]) -> list[dict]:
    result = []
    for qa in rows:
        rid = qa["record_id"]
        base, _, axis_text = rid.rpartition("-axis")
        original = originals.get(base)
        if original is None or axis_text not in {"0", "1"}:
            raise ValueError(f'Unmatched diagnostic frame example: {rid}')
        axis = int(axis_text)
        label_value = original["evaluator_only"]["action_label_device_axes_m"]["xy"[axis]]
        actor = dict(qa["actor_inputs"])
        actor["instruction"] = (
            f"Using the calibration observations, is the numerical device command on "
            f"the {'x' if axis == 0 else 'y'} axis positive (A) or negative (B)? Reply A or B.")
        result.append({**qa, "actor_inputs": actor,
                       "targets": {"answer": "A" if label_value > 0 else "B"},
                       "diagnostic_kind": "device_frame"})
    return result


def _arithmetic_rows(rows: list[dict]) -> list[dict]:
    candidates = []
    for a in range(3, 11):
        for b in (1, 2):
            answer = "A" if (a + b) % 2 == 0 else "B"
            candidates.append({"record_id": f"unique-arithmetic-{a}-{b}",
                "targets": {"answer": answer}, "actor_inputs": {
                    "images": [], "calibration_observations": [],
                    "instruction": f"Is {a} + {b} even (A) or odd (B)? Reply A or B."}})
    return balanced_select(candidates, 16)


def parse_generated_choice(text: str) -> str | None:
    """Accept an explicit answer, never infer a choice from arbitrary reasoning."""
    text = text.strip()
    if re.fullmatch(r"[AB][.!]?", text):
        return text[0]
    matches = re.findall(r"(?:final answer|answer)\s*(?:is\s*:|is|:)\s*\*{0,2}([AB])\b", text, re.I)
    return matches[-1].upper() if matches else None


def rewrite_instruction_native_words(instruction: str) -> tuple[str, tuple[str, str]]:
    """Rewrite known A/B prompts without leaking labels or gold targets."""
    parity = re.fullmatch(
        r"Is (\d+) \+ (\d+) even \(A\) or odd \(B\)\? Reply A or B\.", instruction)
    if parity:
        a, b = parity.groups()
        return f"Is {a} + {b} even or odd? Reply with one word: even or odd.", ("even", "odd")
    device = re.fullmatch(
        r"(?:(Using the calibration observations, )?[Ii]s the numerical device command on the ([xy]) axis|In robot-base coordinates, is the required ([xy]) displacement) positive \(A\) or negative \(B\)\? Reply A or B\.",
        instruction)
    if device:
        if device.group(3):
            rewritten = (f"In robot-base coordinates, is the required {device.group(3)} displacement positive or negative? "
                         "Reply with one word: positive or negative.")
        else:
            prefix, axis = device.group(1), device.group(2)
            rewritten = (f"{prefix or ''}is the numerical device command on the {axis} axis positive or negative? "
                         "Reply with one word: positive or negative.")
        return rewritten, ("positive", "negative")
    raise ValueError(f"No native-word rewrite is defined for instruction: {instruction!r}")


def rewrite_instruction_native_words_reasoned(instruction: str) -> tuple[str, tuple[str, str]]:
    """Use the native word mapping and request brief reasoning plus a final word."""
    rewritten, word_pair = rewrite_instruction_native_words(instruction)
    short_form = f"Reply with one word: {word_pair[0]} or {word_pair[1]}."
    reasoned_form = (f"Work through the necessary reasoning briefly, then finish with "
                     f"Answer: {word_pair[0]} or Answer: {word_pair[1]}.")
    if not rewritten.endswith(short_form):
        raise ValueError("Native-word instruction has an unexpected response-format suffix")
    return rewritten[:-len(short_form)] + reasoned_form, word_pair


def parse_generated_word_choice(text: str, word_pair: tuple[str, str]) -> str | None:
    """Parse an exact native word or explicit terminal Answer field only."""
    first, second = (re.escape(word.lower()) for word in word_pair)
    value = text.strip().lower()
    match = re.fullmatch(rf"\**\s*({first}|{second})\s*\**[.!]?", value)
    if match is None:
        match = re.search(rf"(?:final\s+)?answer\s*:\s*\**\s*({first}|{second})\s*\**[.!]?\s*$", value)
    if match is None:
        return None
    return "A" if match.group(1) == word_pair[0].lower() else "B"


def _summary(rows: list[dict]) -> dict:
    return {"examples": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
            "forced_available": sum(r["forced_available"] for r in rows),
            "forced_accuracy_available_denominator": (
                sum(r["correct"] for r in rows if r["forced_available"]) /
                sum(r["forced_available"] for r in rows) if any(r["forced_available"] for r in rows) else None),
            "forced_choice_coverage": sum(r["forced_available"] for r in rows) / len(rows) if rows else None,
            "label_counts": dict(sorted(Counter(r["label"] for r in rows).items())),
            "unique_questions": len({r["instruction"] for r in rows}),
            "generated_accuracy": sum(r["generated_correct"] for r in rows) / len(rows) if rows else None,
            "generated_answer_coverage": sum(r["real"]["generated_choice"] is not None for r in rows) / len(rows) if rows else None,
            "blank_generated_accuracy": sum(r["blank_generated_correct"] for r in rows) / len(rows) if rows else None,
            "blank_accuracy": (sum(r["blank_correct"] for r in rows) / len(rows) if rows else None),
            "rows": rows}


def evaluate_foundation(model_path: str, records_path: str, output_dir: str, *,
                        prompt_controls: bool = False, generation_token_limit: int = 128,
                        answer_style: str = "original_ab",
                        progress_commit=None, resume_dir: str | None = None,
                        model_id: str = MODEL_ID,
                        model_revision: str = MODEL_REVISION) -> dict:
    """Evaluate frozen Qwen on balanced real/blank images and text arithmetic."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from sep.transfer_records import build_transfer_records
    from sep.transfer_training import calibration_prompt

    if type(generation_token_limit) is not int or not 128 <= generation_token_limit <= 512:
        raise ValueError("generation token limit must be an integer in 128..512")
    if answer_style not in {"original_ab", "native_words_v1", "native_words_reasoned_v1"}:
        raise ValueError("unsupported answer_style")
    if (model_id not in _SUPPORTED_MODEL_IDS or not isinstance(model_revision, str) or
            re.fullmatch(r"[0-9a-f]{40}", model_revision) is None):
        raise ValueError("model identity must be a supported Qwen3-VL model with an immutable revision")
    start = time.monotonic()
    source = Path(records_path)
    source_rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    data = build_transfer_records(source_rows)
    originals = {row["record_id"]: row for row in source_rows if row.get("record_type") == "imitation"}
    language = balanced_select(data["arms"]["language_test"], 16)
    device_rows = balanced_select(_device_frame_rows(data["arms"]["language_test"], originals), 16)
    arithmetic = _arithmetic_rows(data["arms"]["irrelevant_language_train"])
    image_arithmetic = balanced_select(data["arms"]["irrelevant_language_train"], 16)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 65536}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    token_a = processor.tokenizer.encode("A", add_special_tokens=False)
    token_b = processor.tokenizer.encode("B", add_special_tokens=False)
    if answer_style == "original_ab" and (len(token_a) != 1 or len(token_b) != 1 or token_a[0] == token_b[0]):
        raise ValueError("A and B must be distinct single tokens for forced-choice scoring")
    cache: dict[str, object] = {}

    def get_image(path: str):
        path = str(source.parent / path)
        if path not in cache:
            image = Image.open(path).convert("RGB")
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
            cache[path] = image
        return cache[path]

    def score(row: dict, *, blank: bool = False) -> dict:
        actor = dict(row["actor_inputs"])
        original_instruction = actor["instruction"]
        word_pair = None
        if answer_style in {"native_words_v1", "native_words_reasoned_v1"}:
            rewrite = (rewrite_instruction_native_words_reasoned
                       if answer_style == "native_words_reasoned_v1"
                       else rewrite_instruction_native_words)
            actor["instruction"], word_pair = rewrite(original_instruction)
            candidate_words = word_pair
            candidate_tokens = [processor.tokenizer.encode(word, add_special_tokens=False)
                                for word in candidate_words]
            forced_available = (all(len(tokens) == 1 for tokens in candidate_tokens) and
                                candidate_tokens[0][0] != candidate_tokens[1][0])
        else:
            candidate_words = ("A", "B")
            candidate_tokens = [token_a, token_b]
            forced_available = True
        paths = _image_paths(row)
        images = [get_image(path) for path in paths]
        if images:
            with Image.open(source.parent / paths[0]) as first_image:
                actor["pixel_coordinate_frame"] = native_pixel_frame(*first_image.size)
        else:
            actor.pop("pixel_coordinate_frame", None)
        prompt = calibration_prompt(actor, temporal_transition=False) if images else actor["instruction"]
        # Replace any inherited ambiguous object references with explicit observable-task wording.
        prompt = prompt.replace("\n" + actor["instruction"],
            "\nIn every real image the yellow sphere is the controlled gripper marker and the red cup is the target. "
            "The required displacement is from the yellow sphere to the red cup. "
            "Calibration observations describe moves of the controlled yellow marker. " + actor["instruction"])
        if row.get("prompt_control") == "minimal_images":
            prompt = actor["instruction"]
        elif row.get("prompt_control") == "context_text":
            images = []
        if blank:
            images = [Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0)) for _ in images]
        content = ([{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}])
        messages = [{"role": "user", "content": content}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[rendered], images=images or None, return_tensors="pt")
        batch = {key: value.to("cuda") if hasattr(value, "to") else value for key, value in batch.items()}
        with torch.inference_mode():
            output = model(**batch, use_cache=False, logits_to_keep=1)
        logits = output.logits[0, -1].float()
        # Preserve the original first-token score and inspect full deterministic answers.
        with torch.inference_mode():
            generated = model.generate(**batch, max_new_tokens=generation_token_limit, do_sample=False, use_cache=True)
        continuation = generated[0, batch["input_ids"].shape[-1]:]
        generated_text = processor.tokenizer.decode(continuation, skip_special_tokens=True)
        generated_choice = (parse_generated_word_choice(generated_text, word_pair)
                            if word_pair is not None else parse_generated_choice(generated_text))
        probs = None
        forced = None
        candidate_ids = [tokens[0] for tokens in candidate_tokens] if forced_available else []
        if forced_available:
            pair = torch.stack((logits[candidate_ids[0]], logits[candidate_ids[1]]))
            probs = torch.softmax(pair, dim=0)
            if not torch.isfinite(probs).all().item():
                raise ValueError('Nonfinite foundation answer probabilities')
            forced = "A" if probs[0].item() >= probs[1].item() else "B"
        top = int(torch.argmax(logits).item())
        decoded = processor.tokenizer.decode([top])
        top_choice = ("A" if top == candidate_ids[0] else "B" if top == candidate_ids[1] else None) if forced_available else None
        grid = batch.get("image_grid_thw")
        if images:
            patch = model.config.vision_config.patch_size
            if grid is None or len(grid) != len(images) or any(
                    int(row[1]) * patch != IMAGE_SIZE or int(row[2]) * patch != IMAGE_SIZE for row in grid):
                raise AssertionError('Observed processor image size differs from declared native pixel frame')
        return {"original_instruction": original_instruction,
                "rewritten_instruction": actor["instruction"], "answer_style": answer_style,
                "generated_text": generated_text, "generated_choice": generated_choice,
                "generated_tokens": int(continuation.numel()), "generation_token_limit": generation_token_limit,
                "forced_available": forced_available, "forced_candidate_words": list(candidate_words),
                "forced_choice": forced,
                "forced_probabilities": ({"A": probs[0].item(), "B": probs[1].item()}
                                          if probs is not None else None),
                "raw_top_token_id": top, "raw_top_token": decoded,
                "raw_top_is_choice": top_choice is not None, "raw_top_choice": top_choice,
                "input_tokens": int(batch["input_ids"].shape[-1]),
                "image_grid_thw": grid.detach().cpu().tolist() if grid is not None else None,
                "model_image_size": [IMAGE_SIZE, IMAGE_SIZE] if images else None}

    groups = {"baseframe_language_test": language, "deviceframe_language_test_diagnostic": device_rows,
              "image_arithmetic": image_arithmetic,
              "unique_text_arithmetic": arithmetic}
    if prompt_controls:
        groups = {"unique_text_arithmetic": arithmetic}
        for mode in ("minimal_images", "context_images", "context_text"):
            examples = []
            for index, text_row in enumerate(arithmetic):
                actor = dict(image_arithmetic[index]["actor_inputs"])
                actor["instruction"] = text_row["actor_inputs"]["instruction"]
                examples.append({"record_id": f"{mode}-{text_row['record_id']}",
                    "actor_inputs": actor, "targets": text_row["targets"], "prompt_control": mode})
            groups["unique_arithmetic_" + mode] = examples
    records_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    progress_settings = _progress_settings(model_id=model_id, model_revision=model_revision,
        records_sha256=records_sha256, answer_style=answer_style,
        generation_token_limit=generation_token_limit, prompt_controls=prompt_controls,
        groups=groups)
    progress_path = Path(output_dir) / "progress.json"
    resume_path = Path(resume_dir) / "progress.json" if resume_dir is not None else None
    if resume_path is not None and not resume_path.is_file():
        raise ValueError(f'No saved partial progress at {resume_path}')
    if resume_path is not None and resume_path.exists():
        saved_progress = json.loads(resume_path.read_text(encoding="utf-8"))
        reusable_rows = _validate_partial_progress(saved_progress, progress_settings, groups)
    else:
        reusable_rows = {}
    progress = {"kind": "frozen_qwen3_vl_partial_progress", "settings": progress_settings,
                "groups": {name: {"rows": list(reusable_rows.get(name, []))} for name in groups}}
    _atomic_write_partial_progress(progress_path, progress, progress_commit)
    reports = {}
    resumed_row_count = sum(len(rows) for rows in reusable_rows.values())
    for name, examples in groups.items():
        scored = list(reusable_rows.get(name, []))
        completed_ids = {row["record_id"] for row in scored}
        for row in examples:
            if row["record_id"] in completed_ids:
                continue
            real = score(row)
            blank_result = score(row, blank=True) if _image_paths(row) else real
            label = row["targets"]["answer"]
            scored.append({"record_id": row["record_id"], "label": label,
                "instruction": row['actor_inputs']['instruction'],
                "rewritten_instruction": real["rewritten_instruction"],
                "answer_style": answer_style,
                "generated_correct": real["generated_choice"] == label,
                "blank_generated_correct": blank_result["generated_choice"] == label,
                "prediction": real["forced_choice"], "correct": real["forced_choice"] == label,
                "forced_available": real["forced_available"],
                "blank_prediction": blank_result["forced_choice"],
                "blank_correct": blank_result["forced_choice"] == label,
                "real": real, "blank": blank_result})
            completed_ids.add(row["record_id"])
            progress["groups"][name]["rows"] = scored
            _atomic_write_partial_progress(progress_path, progress, progress_commit)
        reports[name] = _summary(scored)
        print(json.dumps({"group": name, **{k: v for k, v in reports[name].items() if k != "rows"}}), flush=True)
    report = {"kind": "frozen_qwen3_vl_prompt_controls" if prompt_controls else "frozen_qwen3_vl_foundation_diagnostic", "model_id": model_id,
        "model_revision": model_revision, "generation_token_limit": generation_token_limit,
        "model_path": str(model_path), "records_path": str(source),
        "task_scope": "prompted frozen-model diagnostic only; no causal comparison or robot transfer claim",
        "answer_style": answer_style,
        "resumed_row_count": resumed_row_count,
        "answer_scoring": {"primary": ("generated_accuracy: strict native-word parse mapped to external A/B target" if answer_style in {"native_words_v1", "native_words_reasoned_v1"} else "generated_accuracy: explicit final A/B answer parsed from saved full response"),
                           "forced_diagnostic": "first-token candidate ranking only; unavailable candidates are excluded from its denominator",
                           "accuracy": "diagnostic first-token candidate ranking only; invalid as answer accuracy when response begins with reasoning",
                           "unparsed_generated_answers": "counted incorrect; coverage reported separately"},
        "sampling": "deterministic lexicographic label-balanced selection, independent of accuracy",
        "model_metadata": {"parameter_count": parameter_count,
                           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                           "language_layers": getattr(getattr(model.config, "text_config", model.config),
                                                       "num_hidden_layers", None),
                           "vision_layers": getattr(getattr(model.config, "vision_config", None),
                                                     "depth", None)},
        "image_preprocess": {"resize": "whole image to 256x256, no crop", "pixel_frame": "pixel-center affine",
                             "processor_resize_disabled_by_size": 65536}, "groups": reports,
        "runtime_seconds": time.monotonic() - start,
        "device": "cuda", "dtype": "bfloat16", "attn_implementation": "sdpa",
        "gpu_memory_peak_bytes": int(torch.cuda.max_memory_allocated())}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
