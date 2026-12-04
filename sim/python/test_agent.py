"""Agent text contract: offsets read by the planner and the actions parsed from its replies."""
import unittest

from agent import describe, parse_action


class DescribeTest(unittest.TestCase):
    def test_ahead_and_right_round_to_whole_metres(self):
        self.assertEqual(describe((12.4, 3.0)), "12 m ahead, 3 m right")

    def test_behind_and_left_use_absolute_values(self):
        self.assertEqual(describe((-2.0, -6.7)), "2 m behind, 7 m left")

    def test_zero_forward_is_ahead(self):
        self.assertEqual(describe((0.0, 0.4)), "0 m ahead, 0 m right")


class ParseActionTest(unittest.TestCase):
    def test_first_valid_action_wins_and_bad_json_is_skipped(self):
        text = '{bad json} then {"action": "explore"} and {"action": "go", "label": "truck"}'
        self.assertEqual(parse_action(text), {"action": "explore"})

    def test_go_label_is_stripped_and_capped_at_60_characters(self):
        self.assertEqual(parse_action('{"action": "go", "label": "  red car  "}'),
                         {"action": "go", "label": "red car"})
        long_label = '{"action": "go", "label": "' + "x" * 100 + '"}'
        self.assertEqual(len(parse_action(long_label)["label"]), 60)

    def test_go_without_a_label_is_rejected(self):
        self.assertIsNone(parse_action('{"action": "go", "label": "   "}'))

    def test_answer_text_is_stringified_and_capped_at_300_characters(self):
        self.assertEqual(parse_action('{"action": "answer", "text": 42}'), {"action": "answer", "text": "42"})
        self.assertEqual(len(parse_action('{"action": "answer", "text": "' + "y" * 400 + '"}')["text"]), 300)

    def test_final_accepts_only_answers(self):
        self.assertIsNone(parse_action('{"action": "explore"}', final=True))
        self.assertEqual(parse_action('{"action": "answer", "text": "done"}', final=True),
                         {"action": "answer", "text": "done"})

    def test_no_json_object_returns_none(self):
        self.assertIsNone(parse_action("I will look around."))


if __name__ == "__main__":
    unittest.main()
