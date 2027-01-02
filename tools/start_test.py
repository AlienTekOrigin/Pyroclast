import os
import tempfile
import unittest
from unittest.mock import patch

from tools import start


class StartLoggingTests(unittest.TestCase):
    def test_shown_redacts_api_keys(self):
        self.assertEqual(
            start.shown(["serve", "--api-key", "not-a-real-key", "--ctx", "10"]),
            "serve --api-key ... --ctx 10",
        )
        self.assertEqual(
            start.shown(["--api-key=not-a-real-key", "--model", "x"]),
            "--api-key=... --model x",
        )

    def test_say_writes_full_utc_timestamp_and_level(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(start, "LOGS", directory), patch.dict(os.environ, {"PYROCLAST_LOG_LEVEL": "info"}):
                start.say("model", "ready")
                with open(os.path.join(directory, "start.log"), encoding="utf8") as log:
                    line = log.read().strip()
                self.assertRegex(line, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z INFO \[model\] ready$")

    def test_debug_is_filtered_at_info_level(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(start, "LOGS", directory), patch.dict(os.environ, {"PYROCLAST_LOG_LEVEL": "info"}):
                start.say("model", "hidden", level="DEBUG")
                self.assertFalse(os.path.exists(os.path.join(directory, "start.log")))


if __name__ == "__main__":
    unittest.main()
