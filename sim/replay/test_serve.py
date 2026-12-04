"""Unit tests for the replay server's pure logic: byte ranges, request paths, recording validation, instructions."""

import json
import tempfile
import unittest
from pathlib import Path

from instructions import INSTRUCTION_LIMIT, parse_instruction
from recording import load_recording
from serve import ReplayServer, byte_span, request_path


MANIFEST_FORMAT = "sim-city-replay-v3"


def write_recording(parent, name="rec-a", environments=None, **manifest_fields):
    """Write a minimal valid recording directory under parent and return its path."""
    root = Path(parent) / name
    root.mkdir()
    environment = {"video": "env0.mp4", "goal": "env0-goal.png"}
    (root / "env0.mp4").write_bytes(b"video")
    (root / "env0-goal.png").write_bytes(b"png")
    manifest = {"format": MANIFEST_FORMAT, "environments": environments or [environment], **manifest_fields}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


class ByteSpanTest(unittest.TestCase):
    def test_no_range_header_serves_whole_file(self):
        self.assertEqual(byte_span([], 1000), (200, 0, 999))

    def test_explicit_range_is_inclusive(self):
        self.assertEqual(byte_span(["bytes=0-99"], 1000), (206, 0, 99))

    def test_open_ended_range_runs_to_end(self):
        self.assertEqual(byte_span(["bytes=1000-"], 1500), (206, 1000, 1499))

    def test_end_past_size_is_clamped(self):
        self.assertEqual(byte_span(["bytes=0-5000"], 100), (206, 0, 99))

    def test_suffix_range_takes_last_bytes(self):
        self.assertEqual(byte_span(["bytes=-50"], 1000), (206, 950, 999))

    def test_suffix_longer_than_file_starts_at_zero(self):
        self.assertEqual(byte_span(["bytes=-500"], 100), (206, 0, 99))

    def test_start_past_end_is_unsatisfiable(self):
        with self.assertRaises(ValueError):
            byte_span(["bytes=1000-"], 1000)

    def test_inverted_range_is_rejected(self):
        with self.assertRaises(ValueError):
            byte_span(["bytes=10-5"], 100)

    def test_bare_dash_and_zero_suffix_are_rejected(self):
        for header in ("bytes=-", "bytes=-0"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                byte_span([header], 100)

    def test_multiple_range_headers_are_rejected(self):
        with self.assertRaises(ValueError):
            byte_span(["bytes=0-1", "bytes=2-3"], 100)

    def test_any_range_on_empty_file_is_rejected(self):
        with self.assertRaises(ValueError):
            byte_span(["bytes=0-0"], 0)


class RequestPathTest(unittest.TestCase):
    def test_query_is_dropped_and_percent_encoding_decoded(self):
        self.assertEqual(request_path("/replay/a%20b/clip.mp4?rev=3"), "/replay/a b/clip.mp4")

    def test_dot_segments_are_rejected_even_when_encoded(self):
        for target in ("/a/../b", "/%2e%2e/secret", "/a/./b"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                request_path(target)

    def test_backslash_nul_and_absolute_urls_are_rejected(self):
        for target in ("/a\\b", "/a%00b", "http://example.com/a", "//example.com/a"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                request_path(target)


class ParseInstructionTest(unittest.TestCase):
    def body(self, instruction):
        return json.dumps({"instruction": instruction}).encode()

    def test_strips_surrounding_whitespace(self):
        self.assertEqual(parse_instruction(self.body("  red car  ")), "red car")

    def test_accepts_length_limit_exactly(self):
        text = "x" * INSTRUCTION_LIMIT
        self.assertEqual(parse_instruction(self.body(text)), text)

    def test_rejects_blank_and_over_limit(self):
        for text in ("   ", "x" * (INSTRUCTION_LIMIT + 1)):
            with self.subTest(length=len(text)), self.assertRaises(ValueError):
                parse_instruction(self.body(text))

    def test_missing_key_and_non_object_body_fail(self):
        with self.assertRaises(KeyError):
            parse_instruction(b"{}")
        with self.assertRaises(TypeError):
            parse_instruction(b"[1]")


class LoadRecordingTest(unittest.TestCase):
    def test_lists_each_environment_file_under_its_recording_url(self):
        with tempfile.TemporaryDirectory() as parent:
            root = write_recording(parent)
            recording = load_recording(root)
            self.assertEqual(recording.name, "rec-a")
            self.assertEqual(recording.episode_count, 1)
            self.assertEqual(set(recording.files), {"/replay/rec-a/env0.mp4", "/replay/rec-a/env0-goal.png"})
            self.assertEqual(recording.files["/replay/rec-a/env0.mp4"].content_type, "video/mp4")
            self.assertEqual(json.loads(recording.manifest)["recording"], "rec-a")

    def test_map_files_are_listed_only_when_the_manifest_declares_them(self):
        with tempfile.TemporaryDirectory() as parent:
            root = write_recording(parent, environments=[{"video": "env0.mp4", "goal": "env0-goal.png",
                                                          "encoder_map": "env0.encoder"}],
                                   encoder_map={"width": 2, "height": 2})
            (root / "env0.encoder").write_bytes(b"\x00" * 12)
            self.assertIn("/replay/rec-a/env0.encoder", load_recording(root).files)

    def test_declared_map_without_its_environment_name_is_rejected(self):
        with tempfile.TemporaryDirectory() as parent:
            root = write_recording(parent, encoder_map={"width": 2, "height": 2})
            with self.assertRaisesRegex(ValueError, "encoder_map"):
                load_recording(root)

    def test_rejects_wrong_format_and_empty_environment_list(self):
        with tempfile.TemporaryDirectory() as parent:
            root = write_recording(parent)
            (root / "manifest.json").write_text(json.dumps({"format": "other", "environments": []}))
            with self.assertRaisesRegex(ValueError, "manifest"):
                load_recording(root)
            (root / "manifest.json").write_text(json.dumps({"format": MANIFEST_FORMAT, "environments": []}))
            with self.assertRaisesRegex(ValueError, "no recorded environments"):
                load_recording(root)

    def test_rejects_unsafe_and_empty_file_names(self):
        with tempfile.TemporaryDirectory() as parent:
            for environment in ({"video": "../env0.mp4", "goal": "env0-goal.png"},
                                {"video": "env0.mp4", "goal": "env0.png"}):
                root = write_recording(parent, name=f"rec-{len(environment['video'])}", environments=[environment])
                with self.subTest(environment=environment), self.assertRaises(ValueError):
                    load_recording(root)
            root = write_recording(parent, name="rec-empty")
            (root / "env0.mp4").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty"):
                load_recording(root)

    def test_rejects_directory_names_outside_the_url_alphabet(self):
        with tempfile.TemporaryDirectory() as parent:
            root = write_recording(parent, name="bad name")
            with self.assertRaisesRegex(ValueError, "recording directory name"):
                load_recording(root)


class ReplayServerTest(unittest.TestCase):
    def setUp(self):
        self.parent = tempfile.TemporaryDirectory()
        self.addCleanup(self.parent.cleanup)

    def make_server(self, name="rec-a", live=None):
        recording = load_recording(write_recording(self.parent.name, name=name))
        server = ReplayServer(("127.0.0.1", 0), recording, live)
        self.addCleanup(server.server_close)
        return server

    def test_status_reports_live_mode_from_configuration(self):
        self.assertFalse(self.make_server(name="rec-a").status["live"])
        self.assertTrue(self.make_server(name="rec-b", live=object()).status["live"])

    def test_try_begin_refuses_while_pipeline_is_working(self):
        server = self.make_server(live=object())
        self.assertTrue(server.try_begin("red car"))
        self.assertEqual(server.status["state"], "framing")
        self.assertFalse(server.try_begin("blue car"))
        server.report(state="flying", instruction="red car")
        self.assertFalse(server.try_begin("blue car"))
        server.report(state="done", instruction="red car")
        self.assertTrue(server.try_begin("blue car"))

    def test_try_begin_allows_a_new_instruction_after_error(self):
        server = self.make_server(live=object())
        self.assertTrue(server.try_begin("red car"))
        server.report(state="error", instruction="red car", message="boom")
        self.assertTrue(server.try_begin("blue car"))

    def test_install_serves_new_recording_and_keeps_old_urls_reachable(self):
        server = self.make_server(name="rec-a")
        server.install(load_recording(write_recording(self.parent.name, name="rec-b")))
        self.assertEqual(server.recording.name, "rec-b")
        self.assertIn("/replay/rec-a/env0.mp4", server.files)
        self.assertIn("/replay/rec-b/env0.mp4", server.files)


if __name__ == "__main__":
    unittest.main()
