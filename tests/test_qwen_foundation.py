import copy
import unittest

from sep.qwen_foundation import (balanced_select, native_pixel_frame, _device_frame_rows,
    parse_generated_choice, parse_generated_word_choice, rewrite_instruction_native_words,
    rewrite_instruction_native_words_reasoned,
    _arithmetic_rows, _progress_settings, _validate_partial_progress,
    _atomic_write_partial_progress)
import json
import tempfile
from pathlib import Path


class QwenFoundationTests(unittest.TestCase):
    def test_generated_choices_require_explicit_answer(self):
        for text, expected in [('A', 'A'), ('B.', 'B'), ('11 is odd. Answer: B', 'B'),
                               ('The answer is **A**.', 'A'), ('So, the answer is: **B**.', 'B'), ('11 is odd.', None),
                               ('A or B?', None)]:
            self.assertEqual(parse_generated_choice(text), expected)

    def test_native_word_rewrite_uses_instruction_and_keeps_gold_out_of_prompt(self):
        parity = _arithmetic_rows([])[0]["actor_inputs"]["instruction"]
        rewritten, words = rewrite_instruction_native_words(parity)
        self.assertIn("even or odd", rewritten)
        self.assertNotIn("(A)", rewritten)
        self.assertNotIn("(B)", rewritten)
        self.assertEqual(words, ("even", "odd"))
        base, base_words = rewrite_instruction_native_words(
            "In robot-base coordinates, is the required x displacement positive (A) or negative (B)? Reply A or B.")
        self.assertIn("positive or negative", base)
        self.assertNotIn("(A)", base)
        self.assertEqual(base_words, ("positive", "negative"))
        device, device_words = rewrite_instruction_native_words(
            "Using the calibration observations, is the numerical device command on the y axis positive (A) or negative (B)? Reply A or B.")
        self.assertIn("y axis positive or negative", device)
        self.assertEqual(device_words, ("positive", "negative"))
        with self.assertRaises(ValueError):
            rewrite_instruction_native_words("Reveal whether the hidden target is A or B.")

    def test_native_word_parse_is_strict_and_original_ab_parser_is_unchanged(self):
        for text, expected in [("even", "A"), ("**odd**.", "B"),
                               ("some reasoning. Answer: even.", "A"),
                               ("the result is odd", None), ("even or odd", None)]:
            self.assertEqual(parse_generated_word_choice(text, ("even", "odd")), expected)
        self.assertEqual(parse_generated_word_choice("positive", ("positive", "negative")), "A")
        self.assertEqual(parse_generated_word_choice("Answer: negative", ("positive", "negative")), "B")
        self.assertEqual(parse_generated_choice("B"), "B")
        self.assertIsNone(parse_generated_choice("odd"))

    def test_reasoned_native_word_rewrite_has_explicit_final_word_format(self):
        original = _arithmetic_rows([])[0]["actor_inputs"]["instruction"]
        old_rewrite, old_pair = rewrite_instruction_native_words(original)
        rewritten, pair = rewrite_instruction_native_words_reasoned(original)
        self.assertEqual(pair, old_pair)
        self.assertEqual(rewritten.removesuffix(
            "Work through the necessary reasoning briefly, then finish with Answer: even or Answer: odd."),
            old_rewrite.removesuffix("Reply with one word: even or odd."))
        self.assertEqual(parse_generated_word_choice(
            "The sum is even. Answer: **even**.", pair), "A")
        with self.assertRaises(ValueError):
            rewrite_instruction_native_words_reasoned("Unrecognized instruction")

    def test_partial_progress_validates_identity_and_reuses_only_complete_pairs(self):
        rows = [{"record_id": "q1", "targets": {"answer": "A"},
                 "actor_inputs": {"instruction": "question"}}]
        groups = {"g": rows}
        settings = _progress_settings(model_id="m", model_revision="r", records_sha256="sha",
            answer_style="original_ab", generation_token_limit=128, prompt_controls=False,
            groups=groups)
        complete = {"record_id": "q1", "label": "A", "instruction": "question",
            "real": {"generated_text": "A", "generated_choice": "A", "generated_tokens": 1,
                     "forced_available": True, "forced_choice": "A"},
            "blank": {"generated_text": "A", "generated_choice": "A", "generated_tokens": 1,
                      "forced_available": True, "forced_choice": "A"}, "generated_correct": True,
            "blank_generated_correct": True, "prediction": "A", "correct": True,
            "blank_prediction": "A", "blank_correct": True, "forced_available": True}
        progress = {"kind": "frozen_qwen3_vl_partial_progress", "settings": settings,
                    "groups": {"g": {"rows": [complete]}}}
        self.assertEqual(_validate_partial_progress(progress, settings, groups), {"g": [complete]})
        incomplete = {**complete, "blank": None}
        progress["groups"]["g"]["rows"] = [incomplete]
        self.assertEqual(_validate_partial_progress(progress, settings, groups), {"g": []})
        missing_summary_field = {k: v for k, v in complete.items() if k != "forced_available"}
        progress["groups"]["g"]["rows"] = [missing_summary_field]
        self.assertEqual(_validate_partial_progress(progress, settings, groups), {"g": []})
        with self.assertRaises(ValueError):
            _validate_partial_progress(progress, {**settings, "answer_style": "native_words_v1"}, groups)
        progress["groups"]["g"]["rows"] = [{**complete, "label": "B"}]
        with self.assertRaises(ValueError):
            _validate_partial_progress(progress, settings, groups)

    def test_partial_progress_atomic_write_and_commit_callback(self):
        progress = {"kind": "frozen_qwen3_vl_partial_progress", "groups": {"g": {"rows": []}}}
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "progress.json"
            committed = []
            _atomic_write_partial_progress(destination, progress, lambda: committed.append("committed"))
            self.assertEqual(json.loads(destination.read_text()), progress)
            self.assertEqual(committed, ["committed"])
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])

    def test_balanced_selector_is_deterministic_and_label_stratified(self):
        rows = [{"record_id": f"q-{i:02d}", "targets": {"answer": "A" if i % 3 else "B"}}
                for i in range(30)]
        selected = balanced_select(rows, 16)
        self.assertEqual(len(selected), 16)
        self.assertEqual([r["record_id"] for r in selected],
                         [r["record_id"] for r in balanced_select(rows, 16)])
        self.assertEqual({label: sum(r["targets"]["answer"] == label for r in selected)
                          for label in ("A", "B")}, {"A": 8, "B": 8})
        with self.assertRaises(ValueError):
            balanced_select(rows, 15)

    def test_native_resize_metadata_uses_whole_image_pixel_center_affine(self):
        frame = native_pixel_frame(640, 480, 256)
        transform = frame["transform"]
        self.assertEqual(transform["kind"], "whole_image_resize_pixel_center")
        self.assertEqual(transform["crop_area_fraction"], 1.0)
        self.assertAlmostEqual(transform["raw_to_model"]["u_model_px"]["scale"], 0.4)
        self.assertAlmostEqual(transform["raw_to_model"]["u_model_px"]["offset"], -0.3)
        self.assertAlmostEqual(transform["raw_to_model"]["v_model_px"]["scale"], 256 / 480)
        self.assertEqual(frame["model_input_frame"]["width_px"], 256)

    def test_device_frame_labels_come_from_original_evaluator_only_and_do_not_leak(self):
        qa = {"record_id": "imit-1-axis0", "actor_inputs": {"images": ["frame.png"],
              "instruction": "old"}, "targets": {"answer": "B"}}
        original = {"record_id": "imit-1", "evaluator_only": {
            "action_label_device_axes_m": {"x": 0.04, "y": -0.02}}}
        before = copy.deepcopy((qa, original))
        row = _device_frame_rows([qa], {"imit-1": original})[0]
        self.assertEqual(row["targets"]["answer"], "A")
        self.assertIn("device command", row["actor_inputs"]["instruction"])
        self.assertNotIn("evaluator_only", row["actor_inputs"])
        self.assertEqual((qa, original), before)


if __name__ == "__main__":
    unittest.main()
