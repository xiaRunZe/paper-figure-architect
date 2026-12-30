"""End-to-end checks for the review workflow, with no network or installed Skill."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / script), *args], text=True, capture_output=True
    )


class FrameworkTests(unittest.TestCase):
    def test_overviews_and_print_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            preview = list((ROOT / "assets").glob("*_framework.png"))
            times = {p: p.stat().st_mtime_ns for p in preview}
            rendered = run("examples/frameworks.py", "--out-dir", tmp)
            self.assertEqual(rendered.returncode, 0, rendered.stderr)
            self.assertEqual(times, {p: p.stat().st_mtime_ns for p in preview})
            for method in ("lora", "transformer", "dpo"):
                with self.subTest(method=method):
                    png = Path(tmp) / f"{method}_framework.png"
                    with Image.open(png) as im:
                        self.assertGreater(im.width, 2000)
                        im.verify()
                    command = [
                        "scripts/check_figure_health.py",
                        "--png",
                        png,
                        "--pdf",
                        png.with_suffix(".pdf"),
                        "--min-font-pt",
                        "8",
                    ]
                    wide = run(*command, "--width-in", "6.8")
                    self.assertEqual(wide.returncode, 0, wide.stdout + wide.stderr)
                    narrow = run(*command, "--width-in", "3.4")
                    self.assertEqual(narrow.returncode, 1, narrow.stdout + narrow.stderr)
                    self.assertIn("Printed size below", narrow.stdout)
