"""Benchmark scoring: counts read from the language model's answers and per-task summaries."""
import unittest

from benchmark import parse_count, summarize


class ParseCountTest(unittest.TestCase):
    def test_digits_and_number_words(self):
        self.assertEqual(parse_count("There are 7 cars."), 7)
        self.assertEqual(parse_count("I count three of them"), 3)
        self.assertEqual(parse_count("twelve"), 12)

    def test_negative_answers_are_zero(self):
        self.assertEqual(parse_count("No cars."), 0)
        self.assertEqual(parse_count("None."), 0)
        self.assertEqual(parse_count("I did not see any"), 0)

    def test_unparseable_text_is_none(self):
        self.assertIsNone(parse_count("The street looks quiet."))
        self.assertIsNone(parse_count(None))


class SummarizeTest(unittest.TestCase):
    @staticmethod
    def count_row(estimate, truth, memory_count=None):
        return {"task": "count", "outcome": "ended", "answer": "x", "estimate": estimate, "truth": truth,
                "memory_count": memory_count}

    def test_count_task_scores_exact_within_one_and_error(self):
        rows = [self.count_row(3, 3, 3), self.count_row(5, 4, 2), self.count_row(None, 2, None)]
        count = summarize(rows)["count"]
        self.assertEqual(count["episodes"], 3)
        self.assertAlmostEqual(count["parsed"], 2 / 3)
        self.assertAlmostEqual(count["exact"], 1 / 3)
        self.assertAlmostEqual(count["within_one"], 2 / 3)
        self.assertAlmostEqual(count["mean_abs_error"], 0.5)
        self.assertAlmostEqual(count["memory_exact"], 1 / 3)

    def test_crashes_count_collisions_and_endings_only(self):
        rows = [{"task": "find", "outcome": "success", "answer": None},
                {"task": "find", "outcome": "collision", "answer": None},
                {"task": "find", "outcome": "left the city", "answer": None}]
        find = summarize(rows)["find"]
        self.assertAlmostEqual(find["crashed"], 2 / 3)
        self.assertAlmostEqual(find["success"], 1 / 3)
        self.assertAlmostEqual(find["answered"], 0.0)

    def test_explore_reports_mean_seen_area(self):
        rows = [{"task": "explore", "outcome": "ended", "answer": None, "seen_m2": 40.0},
                {"task": "explore", "outcome": "ended", "answer": None, "seen_m2": 60.0}]
        self.assertEqual(summarize(rows)["explore"]["mean_seen_m2"], 50.0)


if __name__ == "__main__":
    unittest.main()
