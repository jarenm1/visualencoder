"""Parsing Gemma's answers into boxes and phrases; the parsers must reject what the pilot cannot use."""
import unittest

import numpy as np

from grounding import object_phrase, parse_box


class ParseBoxTest(unittest.TestCase):
    def test_box_is_read_in_xyxy_order_from_the_0_1000_grid(self):
        # Gemma answers [ymin, xmin, ymax, xmax] on a 0-1000 grid
        box = parse_box('[{"box_2d": [100, 200, 500, 800], "label": "car"}]')
        np.testing.assert_allclose(box, (0.2, 0.1, 0.8, 0.5))

    def test_no_box_answer_is_none(self):
        self.assertIsNone(parse_box("[]"))

    def test_degenerate_box_is_none(self):
        self.assertIsNone(parse_box('[{"box_2d": [500, 200, 500, 800], "label": "car"}]'))


class ObjectPhraseTest(unittest.TestCase):
    def test_asset_names_become_plain_noun_phrases(self):
        self.assertEqual(object_phrase("cars:sedan-sports"), "sports sedan")
        self.assertEqual(object_phrase("suburban:building-type-c"), "building")
        self.assertEqual(object_phrase("nature:stone_largeB"), "large stone")


if __name__ == "__main__":
    unittest.main()
