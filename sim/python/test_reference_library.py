"""Reference library phrase matching: a named type resolves to the library key it shares the most words with."""
import json
import tempfile
import unittest
from pathlib import Path

from reference_library import ReferenceLibrary


class ReferenceMatchTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        index = {"truck": [{"file": "truck.png"}], "red car": [{"file": "red-car.png"}],
                 "building": [{"file": "building.png"}]}
        Path(self.directory.name, "index.json").write_text(json.dumps(index))
        self.library = ReferenceLibrary(self.directory.name, device="cpu")

    def tearDown(self):
        self.directory.cleanup()

    def test_exact_phrase_wins_over_partial_overlap(self):
        self.assertEqual(self.library.match("Red Car"), "red car")

    def test_shared_word_selects_the_phrase(self):
        self.assertEqual(self.library.match("the truck"), "truck")

    def test_no_shared_words_matches_nothing(self):
        self.assertIsNone(self.library.match("spaceship"))


if __name__ == "__main__":
    unittest.main()
