import unittest

from sep.visual_verifier import scripted_wrist_decision


class FakeImage:
    """Tiny HWC-like image with tuple pixels; avoids imaging dependencies."""
    def __init__(self, width, height, color=(255, 255, 255), patch=None):
        self.width = width
        self.height = height
        self.rows = [[color for _ in range(width)] for _ in range(height)]
        if patch:
            x0, y0, x1, y1, patch_color = patch
            for y in range(y0, y1):
                for x in range(x0, x1):
                    self.rows[y][x] = patch_color

    def __len__(self):
        return self.height

    def __getitem__(self, index):
        return self.rows[index]


class VisualVerifierTests(unittest.TestCase):
    def test_blank_white_frame_requests_revision(self):
        self.assertEqual(scripted_wrist_decision(FakeImage(100, 100))["decision"], "REVISE")

    def test_black_frame_requests_verification(self):
        image = FakeImage(100, 100, color=(0, 0, 0))
        result = scripted_wrist_decision(image)
        self.assertEqual(result["decision"], "VERIFY")
        self.assertEqual(result["diagnostics"]["bright_fraction"], 0)

    def test_clipped_edge_cup_region_is_accepted(self):
        image = FakeImage(100, 100, patch=(0, 40, 20, 70, (20, 20, 20)))
        self.assertEqual(scripted_wrist_decision(image)["decision"], "ACCEPT")

    def test_centered_dark_region_requests_revision(self):
        image = FakeImage(100, 100, patch=(40, 40, 60, 70, (20, 20, 20)))
        result = scripted_wrist_decision(image)
        self.assertEqual(result["decision"], "REVISE")
        self.assertIn("threshold_version", result["diagnostics"])


if __name__ == "__main__":
    unittest.main()
