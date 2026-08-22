import unittest

from scripts.visual_queue_check import match


class VisualCheck(unittest.TestCase):
    def test_one_track_cannot_cover_two_marks(self):
        self.assertEqual(match([[0, 0], [2, 0]], [[7, "car", 0, 0]], 14), {0: 7})

    def test_missing_and_unrelated(self):
        self.assertEqual(match([[0, 0]], [], 14), {})
        self.assertEqual(match([[0, 0]], [[7, "car", 15, 0]], 14), {})

    def test_assignment_prioritizes_valid_pairs(self):
        self.assertEqual(
            match([[0, 0], [10, 0]], [[7, "car", 1, 0], [8, "car", -10, 0]], 10),
            {0: 8, 1: 7},
        )
