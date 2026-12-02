"""Narrow request-state controls for a frozen Qwen3-VL checkpoint.

This is a prompted model diagnostic only. It does not train a model or establish
physical transfer, robot control, or model capability beyond these queries.
"""
from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path

from sep.qwen_foundation import _arithmetic_rows, parse_generated_choice


def _choice(row: dict, text: str) -> dict:
    parsed = parse_generated_choice(text)
    gold = row["targets"]["answer"]
    return {"record_id": row["record_id"], "label": gold,
            "instruction": row["actor_inputs"]["instruction"],
            "raw_text": text, "parsed_choice": parsed,
            "correct": parsed == gold, "has_explicit_answer": parsed is not None}


def _parse_integer(text: str) -> int | None:
    """Accept a number-only response, optionally wrapped in whitespace/punctuation."""
    match = re.fullmatch(r"\s*[-+]?\d+\s*[.!]?\s*", text)
    return int(match.group(0).strip().rstrip(".!")) if match else None


def _parse_parity_word(text: str) -> str | None:
    """Parse only a whole-word response or an explicit final Answer: field."""
    value = text.strip().lower()
    if value in {"even", "odd"}:
        return value
    match = re.search(r"(?:final\s+)?answer\s*:\s*(even|odd)\s*[.!]?\s*$", value)
    return match.group(1) if match else None


def _rope_deltas(model) -> list | None:
    value = getattr(getattr(model, "model", None), "rope_deltas", None)
    return value.detach().cpu().tolist() if value is not None else None


def _stats(rows: list[dict]) -> dict:
    return {"examples": len(rows), "correct": sum(r["correct"] for r in rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
            "answer_coverage": sum(r["parsed_choice"] is not None for r in rows) / len(rows) if rows else None,
            "rows": rows}


def evaluate_sanity(model_path: str, records_path: str, output_dir: str, *,
                    model_id: str, model_revision: str) -> dict:
    """Compare canonical and legacy request paths, then probe after one image.

    Two independent model loads run the text phases in opposite orders. Each
    order also records eight free-response addition controls before its image
    prime. All model and processor imports remain inside this remote-only entry.
    """
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if model_id not in {"Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"}:
        raise ValueError("unsupported Qwen3-VL model id")
    if not re.fullmatch(r"[0-9a-f]{40}", model_revision):
        raise ValueError("model revision must be a full immutable commit")
    start = time.monotonic()
    source = Path(records_path)
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    arithmetic = _arithmetic_rows([])
    image_paths = []
    for row in records:
        if row.get("record_type") == "imitation":
            actor = row.get("actor_inputs", {})
            image_paths = actor.get("images", [])
            if not image_paths and isinstance(actor.get("rgb_path"), str):
                image_paths = [actor["rgb_path"]]
            if not image_paths:
                image_paths = actor.get("transition_images", [])
            if image_paths:
                break
    if not image_paths:
        raise ValueError("records contain no imitation image for the one-image prime")
    image_path = Path(image_paths[0])
    if not image_path.is_absolute():
        image_path = source.parent / image_path
    with Image.open(image_path) as im:
        prime_image = im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)

    # Fixed, simple sums; these have explicit integer golds and are not used to
    # select the balanced A/B arithmetic rows.
    additions = [(1, 1), (2, 3), (4, 5), (7, 2), (9, 6), (12, 8), (17, 4), (23, 19)]
    addition_rows = [{"record_id": f"free-addition-{a}-{b}", "gold": a + b,
                      "instruction": f"What is {a} + {b}? Reply with the number only."}
                     for a, b in additions]
    reports = {}
    for order_name, phase_order in (("canonical_first", ("canonical", "legacy")),
                                    ("legacy_first", ("legacy", "canonical"))):
        processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        config = model.config
        before = _rope_deltas(model)
        torch.cuda.reset_peak_memory_stats()

        def canonical_batch(prompt: str, image=None):
            content = []
            if image is not None:
                content.append({"type": "image", "image": image})
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            batch = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt")
            metadata = {"batch_keys_before_model_device_transfer": sorted(batch.keys()),
                        "token_type_ids_present_before_canonical_removal": "token_type_ids" in batch}
            batch.pop("token_type_ids", None)
            batch = {key: value.to("cuda") if hasattr(value, "to") else value
                     for key, value in batch.items()}
            return batch, metadata

        def legacy_batch(prompt: str):
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            rendered = processor.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=True)
            batch = processor(text=[rendered], return_tensors="pt")
            metadata = {"batch_keys_before_model_device_transfer": sorted(batch.keys()),
                        "token_type_ids_present_before_model_call": "token_type_ids" in batch}
            batch = {key: value.to("cuda") if hasattr(value, "to") else value
                     for key, value in batch.items()}
            return batch, metadata

        def run_phase(kind: str) -> list[dict]:
            results = []
            for row in arithmetic:
                prompt = row["actor_inputs"]["instruction"]
                batch, batch_metadata = canonical_batch(prompt) if kind == "canonical" else legacy_batch(prompt)
                if kind == "legacy":
                    # Capture the forced-score forward's state, then run the
                    # same batch through uncached prefill+greedy generation.
                    with torch.inference_mode():
                        model(**batch, use_cache=False, logits_to_keep=1)
                rope_before_generate = _rope_deltas(model)
                with torch.inference_mode():
                    generated = model.generate(**batch, max_new_tokens=128,
                                               do_sample=False, use_cache=True)
                continuation = generated[0, batch["input_ids"].shape[-1]:]
                text = processor.tokenizer.decode(continuation, skip_special_tokens=True)
                result = _choice(row, text)
                result.update({"generated_token_ids": continuation.detach().cpu().tolist(),
                               "generated_tokens": int(continuation.numel()),
                               "token_limit": 128,
                               "truncated_at_limit": int(continuation.numel()) >= 128,
                               "input_token_ids": batch["input_ids"][0].detach().cpu().tolist(),
                               "input_tokens": int(batch["input_ids"].shape[-1]),
                               "batch_metadata": batch_metadata,
                               "rope_deltas_before_generate": rope_before_generate,
                               "rope_deltas_after_generate": _rope_deltas(model)})
                results.append(result)
            return results

        phase_results = {}
        for phase in phase_order:
            phase_results[phase] = run_phase(phase)
        canonical_ids = [r["input_token_ids"] for r in phase_results["canonical"]]
        legacy_ids = [r["input_token_ids"] for r in phase_results["legacy"]]
        input_ids_equal = canonical_ids == legacy_ids

        addition_results = []
        for row in addition_rows:
            batch, _ = canonical_batch(row["instruction"])
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=128,
                                           do_sample=False, use_cache=True)
            continuation = generated[0, batch["input_ids"].shape[-1]:]
            text = processor.tokenizer.decode(continuation, skip_special_tokens=True)
            parsed = _parse_integer(text)
            addition_results.append({"record_id": row["record_id"], "question": row["instruction"],
                "gold": row["gold"], "raw_text": text, "generated_token_ids": continuation.detach().cpu().tolist(),
                "generated_tokens": int(continuation.numel()), "token_limit": 128,
                "truncated_at_limit": int(continuation.numel()) >= 128,
                "parsed_integer": parsed, "correct": parsed == row["gold"]})

        prime_batch, _ = canonical_batch(
            "Describe the image in one short sentence.", image=prime_image)
        with torch.inference_mode():
            model.generate(**prime_batch, max_new_tokens=128, do_sample=False, use_cache=True)
        rope_after_prime = _rope_deltas(model)
        after_vision = run_phase("canonical")
        reports[order_name] = {
            "phase_order": list(phase_order),
            "model_metadata": {"parameter_count": parameter_count,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "text_layers": getattr(getattr(config, "text_config", config), "num_hidden_layers", None),
                "vision_layers": getattr(getattr(config, "vision_config", None), "depth", None),
                "gpu_name": torch.cuda.get_device_name()},
            "canonical": _stats(phase_results["canonical"]),
            "legacy_forced_then_generate": _stats(phase_results["legacy"]),
            "canonical_legacy_input_ids_equal": input_ids_equal,
            "canonical_legacy_input_ids_match_count": sum(
                a == b for a, b in zip(canonical_ids, legacy_ids)),
            "free_response_addition": {
                "examples": len(addition_results),
                "exact_integer_coverage": sum(r["parsed_integer"] is not None for r in addition_results),
                "correct": sum(r["correct"] for r in addition_results),
                "accuracy": sum(r["correct"] for r in addition_results) / len(addition_results),
                "truncated": sum(r["truncated_at_limit"] for r in addition_results),
                "rows": addition_results},
            "image_prime": {"record_image_path": str(image_path),
                            "image_size": [256, 256], "prompt": "Describe the image in one short sentence.",
                            "rope_deltas_before": before, "rope_deltas_after": rope_after_prime},
            "canonical_after_image_prime": _stats(after_vision),
            "truncation_counts": {
                "canonical": sum(r["truncated_at_limit"] for r in phase_results["canonical"]),
                "legacy_forced_then_generate": sum(r["truncated_at_limit"] for r in phase_results["legacy"]),
                "canonical_after_image_prime": sum(r["truncated_at_limit"] for r in after_vision)},
            "gpu_memory_peak_bytes": int(torch.cuda.max_memory_allocated())}
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    report = {"kind": "frozen_qwen3_vl_request_state_sanity",
        "model_id": model_id, "model_revision": model_revision, "model_path": str(model_path),
        "records_path": str(source), "device": "cuda", "dtype": "bfloat16",
        "attn_implementation": "sdpa", "generation": {"do_sample": False,
        "canonical_and_legacy_max_new_tokens": 128, "addition_max_new_tokens": 128,
        "image_prime_max_new_tokens": 128},
        "task_scope": "request-state and prompt-path diagnostic only; no training, causal or physical-transfer claim",
        "canonical_path": "apply_chat_template(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt'); log original batch keys/token_type_ids presence, remove token_type_ids per official example; generate",
        "legacy_path": "apply_chat_template(tokenize=False); processor(text=...); log and retain all processor outputs including token_type_ids, then direct forced-score forward(use_cache=False, logits_to_keep=1) and generate same batch",
        "text_cases": len(arithmetic), "label_counts": {label: sum(r["targets"]["answer"] == label for r in arithmetic) for label in ("A", "B")},
        "image_prime_source": "first available image from an imitation record; whole image resized to 256x256",
        "orders": reports, "runtime_seconds": time.monotonic() - start}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate_answer_format(model_path: str, output_dir: str, *,
                           model_id: str, model_revision: str) -> dict:
    """Qualify arithmetic answer formats with one fresh frozen canonical model.

    All four prompt templates are fixed here before inference. This is a
    prompted response-format diagnostic only, not a transfer or control claim.
    """
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if model_id not in {"Qwen/Qwen3-VL-2B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"}:
        raise ValueError("unsupported Qwen3-VL model id")
    if not re.fullmatch(r"[0-9a-f]{40}", model_revision):
        raise ValueError("model revision must be a full immutable commit")
    start = time.monotonic()
    cases = _arithmetic_rows([])
    compiled = []
    for row in cases:
        match = re.fullmatch(r"Is (\d+) \+ (\d+) even \(A\) or odd \(B\)\? Reply A or B\.",
                             row["actor_inputs"]["instruction"])
        if match is None:
            raise ValueError(f"unexpected arithmetic prompt: {row['actor_inputs']['instruction']}")
        a, b = map(int, match.groups())
        parity = "even" if (a + b) % 2 == 0 else "odd"
        compiled.append({"record_id": row["record_id"], "a": a, "b": b,
                         "sum": a + b, "gold_parity": parity,
                         "gold_label": row["targets"]["answer"]})

    # Prompt definitions are immutable and outcome independent.
    groups = {
        "original_ab_parity": {
            "template": "Is {a} + {b} even (A) or odd (B)? Reply A or B.",
            "answer_kind": "label"},
        "explicit_ab_direct": {
            "template": "A means even and B means odd. Is {a} + {b} even or odd? Reply with only A or B.",
            "answer_kind": "label"},
        "direct_word_parity": {
            "template": "Is {a} + {b} even or odd? Reply with one word: even or odd.",
            "answer_kind": "parity_word"},
        "clarified_ab_with_reasoning": {
            "template": "A means even; B means odd. Calculate {a} + {b}, explain the parity briefly, and end with Answer: A or Answer: B.",
            "answer_kind": "label"},
        "literal_format_copy": {
            "template": "Reply with only the letter {literal_label}.",
            "answer_kind": "label"},
    }

    processor = AutoProcessor.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    reports = {}

    for group_name, spec in groups.items():
        results = []
        for case_index, case in enumerate(compiled):
            literal_label = "A" if case_index % 2 == 0 else "B"
            prompt = spec["template"].format(a=case["a"], b=case["b"], literal_label=literal_label)
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            batch = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt")
            batch.pop("token_type_ids", None)
            batch = {key: value.to("cuda") if hasattr(value, "to") else value
                     for key, value in batch.items()}
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=256,
                                           do_sample=False, use_cache=True)
            continuation = generated[0, batch["input_ids"].shape[-1]:]
            text = processor.tokenizer.decode(continuation, skip_special_tokens=True)
            parsed_label = parse_generated_choice(text) if spec["answer_kind"] == "label" else None
            parsed_word = _parse_parity_word(text) if spec["answer_kind"] == "parity_word" else None
            parsed_parity = ("even" if parsed_label == "A" else "odd" if parsed_label == "B"
                             else parsed_word)
            results.append({"record_id": case["record_id"], "a": case["a"], "b": case["b"],
                "gold_sum": case["sum"], "gold_parity": case["gold_parity"],
                "gold_label": literal_label if group_name == "literal_format_copy" else case["gold_label"],
                "arithmetic_gold_label": case["gold_label"], "prompt": prompt,
                "raw_text": text, "generated_token_ids": continuation.detach().cpu().tolist(),
                "generated_tokens": int(continuation.numel()), "token_limit": 256,
                "truncated_at_limit": int(continuation.numel()) >= 256,
                "parsed_label": parsed_label, "parsed_parity_word": parsed_word,
                "parsed_parity": parsed_parity,
                "answer_covered": parsed_parity is not None,
                "correct": (parsed_label == literal_label if group_name == "literal_format_copy" else
                            parsed_parity == case["gold_parity"]),
                "input_token_ids": batch["input_ids"][0].detach().cpu().tolist(),
                "input_tokens": int(batch["input_ids"].shape[-1])})
        reports[group_name] = {"examples": len(results),
            "correct": sum(row["correct"] for row in results),
            "accuracy": sum(row["correct"] for row in results) / len(results),
            "answer_coverage": sum(row["answer_covered"] for row in results) / len(results),
            "unparsed": sum(not row["answer_covered"] for row in results),
            "truncated": sum(row["truncated_at_limit"] for row in results),
            "rows": results}

    report = {"kind": "frozen_qwen3_vl_answer_format_qualification",
        "model_id": model_id, "model_revision": model_revision, "model_path": str(model_path),
        "device": "cuda", "dtype": "bfloat16", "attn_implementation": "sdpa",
        "generation": {"do_sample": False, "max_new_tokens": 256},
        "task_scope": "prompted arithmetic response-format diagnostic and literal-copy control only; copy controls are not arithmetic accuracy; no training or physical/transfer claim",
        "canonical_path": "apply_chat_template(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt'); remove token_type_ids; greedy generate",
        "model_metadata": {"parameter_count": parameter_count,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "text_layers": getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", None),
            "vision_layers": getattr(getattr(model.config, "vision_config", None), "depth", None),
            "gpu_name": torch.cuda.get_device_name()},
        "prompt_templates_fixed_before_inference": {name: value["template"] for name, value in groups.items()},
        "examples": len(compiled),
        "label_counts": {label: sum(row["gold_label"] == label for row in compiled) for label in ("A", "B")},
        "parity_counts": {parity: sum(row["gold_parity"] == parity for row in compiled) for parity in ("even", "odd")},
        "parse_policy": {"label": "explicit A/B choice only via parse_generated_choice",
            "parity_word": "whole response exactly even/odd or final explicit Answer: even/odd; no inference from free text"},
        "groups": reports, "runtime_seconds": time.monotonic() - start,
        "gpu_memory_peak_bytes": int(torch.cuda.max_memory_allocated())}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
