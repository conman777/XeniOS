"""Regression tests for matched gameplay capture comparisons."""

import json
from pathlib import Path
import tempfile
import unittest

from compare_gameplay import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = self.capture(1)
        self.b = self.capture(2, "b")

    def capture(self, number, apk="a", frames=20, seconds=1, **settings):
        folder = self.root / str(number)
        folder.mkdir()
        meta = dict(
            Serial="emulator-5580", Scene="Stationary", Package="jp.xenios",
            Device={"ro.build.fingerprint": "build", "ro.product.model": "avd",
                    "ro.kernel.qemu": "1", "AppAbi": "x86_64", "PageSize": 4096,
                    "Display": "720x1280", "CompositorGles": "Virtual GPU"},
            StartedUtc=f"2026-12-12T00:00:{number:02d}Z", RequestedSeconds=seconds,
            PidBefore=str(number), PidAfter=str(number), ApkSha256=[apk * 64],
        )
        meta.update(settings)
        (folder / "metadata.json").write_text(json.dumps(meta))
        summary = dict(SamplesWithCompilation=0, CounterGaps=0, Refreshed=frames,
                       MeasuredMilliseconds=seconds * 1000,
                       Presentation=dict(PresentedFrames=frames))
        (folder / "summary.json").write_text(json.dumps(summary))
        values = [str((number * 10 + i * seconds / frames) * 1e9) for i in range(frames + 1)]
        (folder / "present-times-ns.txt").write_text(
            "\n".join(str(round(float(t))) for t in values))
        return folder

    def test_weights_by_time_and_excludes_gaps_between_runs(self):
        c = self.capture(3, frames=30, seconds=3)
        result = compare([self.a, c], [self.b], "presented")
        self.assertEqual(result["before"]["fps"], 12.5)
        self.assertEqual(result["before"]["p95_ms"], 100)
        self.assertEqual(result["delta_percent"], 60)
        self.assertEqual(compare([self.a, c], [self.b], "refreshed")["before"]["fps"], 12.5)

    def test_incompatible_captures(self):
        for index, override in enumerate((
            {"Scene": "Cutscene"}, {"Scene": ""}, {"Serial": "Odin"},
            {"Package": "other"}, {"Device": {"AppAbi": "arm64-v8a"}},
            {"PidAfter": "99"}, {"ApkSha256": []}, {"RequestedSeconds": 5},
        ), 3):
            with self.subTest(override=override), self.assertRaises(ValueError):
                compare([self.a], [self.capture(index, "b", **override)], "presented")
        with self.assertRaises(ValueError):
            compare([self.a, self.a], [self.b], "presented")
        with self.assertRaises(ValueError):
            compare([self.a, self.b], [self.capture(20, "c")], "presented")

    def test_mixed_graphics_device_is_rejected(self):
        path = self.b / "metadata.json"
        meta = json.loads(path.read_text())
        meta["Device"]["CompositorGles"] = "another GPU"
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Device|GPU"):
            compare([self.a], [self.b], "presented")

    def test_corrupt_timestamps_and_log_gaps(self):
        (self.a / "present-times-ns.txt").write_text("1\n3\n2\n")
        with self.assertRaises(ValueError):
            compare([self.a], [self.b], "presented")
        path = self.b / "summary.json"
        summary = json.loads(path.read_text())
        summary["CounterGaps"] = 1
        path.write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            compare([self.a], [self.b], "refreshed")

    def test_still_warming_is_visible(self):
        path = self.a / "summary.json"
        summary = json.loads(path.read_text())
        summary["SamplesWithCompilation"] = 2
        path.write_text(json.dumps(summary))
        report = compare([self.a], [self.b], "presented")
        self.assertTrue(any("compilation" in w for w in report["warnings"]))


if __name__ == "__main__":
    unittest.main()
