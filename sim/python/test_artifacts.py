"""Artifact helpers: sorted JSON emission and streamed file hashing."""
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from sim_rl.artifacts import HASH_BLOCK_BYTES, emit, sha256


class EmitTest(unittest.TestCase):
    def test_writes_sorted_indented_json_creating_parent_directories(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "nested" / "out.json"
            emit({"b": 1, "a": [2]}, path)
            self.assertEqual(path.read_text(), '{\n  "a": [\n    2\n  ],\n  "b": 1\n}\n')

    def test_prints_to_stdout_without_a_path(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            emit({"k": "v"})
        self.assertEqual(buffer.getvalue(), '{\n  "k": "v"\n}\n')


class Sha256Test(unittest.TestCase):
    def test_matches_hashlib_across_block_boundaries(self):
        payload = bytes(i % 251 for i in range(2 * HASH_BLOCK_BYTES + 5))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "blob.bin"
            path.write_bytes(payload)
            self.assertEqual(sha256(path), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    unittest.main()
