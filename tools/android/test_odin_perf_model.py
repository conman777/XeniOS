"""Unit tests for the Odin2 Portal (Adreno 740) workload-to-FPS performance predictor."""

from pathlib import Path
import tempfile
import unittest

import compare_gameplay
import odin_perf_model as opm


# Simulated PC AVD log on Halo: Reach gameplay_hud WITH NVIDIA/gfxstream's
# 8x VK_EXT_shader_stencil_export fallback (transfer_draws=293 vs Odin's 43)
# and coarse_draws=0 / coarse_eligible=1256 (no hardware VK_KHR_fragment_shading_rate).
SAMPLE_REACH_AVD_LOG = """\
12-14 13:42:43.000  1000  1001 I xenia   : i> SwapSummary dt_ms=5695 swaps=367 (+3) refreshed=367 (+3) swap_fps=0.50 pipelines live=322 placeholders=0 null=0 queued=0 busy=0 deferred=0 warming=0
12-14 13:42:43.001  1000  1001 I xenia   : i> GpuWork per_swap render_passes=159.7 rp_mpix=114.5 draws=2022.7 dispatches=797.0 barriers=787.7 copies=406.7 clears=19.3 hoisted_uploads=586.3 uploaded_kib=39873 verified_kib=395 coarse_draws=0.0 coarse_eligible=759.7
12-14 13:42:43.002  1000  1001 I xenia   : i> GpuTime per_swap total=6.7ms glue=4.5ms (dispatch=0.8ms/772 copy=3.1ms/401)
12-14 13:42:43.003  1000  1001 I xenia   : i> GpuCat per_swap guest=1.00ms/80.0 transfer=0.80ms/50.0 other=0.20ms/30.0
12-14 13:42:43.004  1000  1001 I xenia   : i> GpuXferSplit per_swap transfer_only=0.30ms/25.0 shared_with_guest_draws=0.50ms/25.0 transfer_draws=300.0 guest_draws_in_transfer_passes=300.0
12-14 13:43:02.000  1000  1001 I xenia   : i> SwapSummary dt_ms=5016 swaps=458 (+53) refreshed=458 (+53) swap_fps=10.60 pipelines live=423 placeholders=0 null=0 queued=0 busy=0 deferred=0 warming=0
12-14 13:43:02.001  1000  1001 I xenia   : i> GpuWork per_swap render_passes=136.7 rp_mpix=103.8 draws=3093.1 dispatches=56.0 barriers=205.5 copies=41.3 clears=31.9 hoisted_uploads=28.4 uploaded_kib=209 verified_kib=12637 coarse_draws=0.0 coarse_eligible=1255.9
12-14 13:43:02.002  1000  1001 I xenia   : i> GpuTime per_swap total=2.6ms glue=0.5ms (dispatch=0.1ms/56 copy=0.3ms/41)
12-14 13:43:02.003  1000  1001 I xenia   : i> GpuCat per_swap guest=1.22ms/68.0 transfer=0.74ms/42.1 other=0.14ms/27.0
12-14 13:43:02.004  1000  1001 I xenia   : i> GpuXferSplit per_swap transfer_only=0.32ms/22.1 shared_with_guest_draws=0.42ms/20.0 transfer_draws=292.7 guest_draws_in_transfer_passes=352.8
12-14 13:43:07.000  1000  1001 I xenia   : i> SwapSummary dt_ms=5075 swaps=509 (+51) refreshed=509 (+51) swap_fps=10.00 pipelines live=423 placeholders=0 null=0 queued=0 busy=0 deferred=0 warming=0
12-14 13:43:07.001  1000  1001 I xenia   : i> GpuWork per_swap render_passes=136.7 rp_mpix=103.8 draws=3093.1 dispatches=56.0 barriers=205.5 copies=41.3 clears=31.9 hoisted_uploads=28.4 uploaded_kib=209 verified_kib=12637 coarse_draws=0.0 coarse_eligible=1255.9
12-14 13:43:07.002  1000  1001 I xenia   : i> GpuTime per_swap total=2.6ms glue=0.5ms (dispatch=0.1ms/56 copy=0.3ms/41)
12-14 13:43:07.003  1000  1001 I xenia   : i> GpuCat per_swap guest=1.22ms/68.0 transfer=0.74ms/42.1 other=0.14ms/27.0
12-14 13:43:07.004  1000  1001 I xenia   : i> GpuXferSplit per_swap transfer_only=0.32ms/22.1 shared_with_guest_draws=0.42ms/20.0 transfer_draws=292.7 guest_draws_in_transfer_passes=352.8
"""

SAMPLE_DOWNPOUR_AVD_LOG = """\
12-14 13:10:00.000  1000  1001 I xenia   : i> SwapSummary dt_ms=5000 swaps=100 (+141) refreshed=100 (+141) swap_fps=28.20 pipelines live=180 placeholders=0 null=0 queued=0 busy=0 deferred=0 warming=0
12-14 13:10:00.001  1000  1001 I xenia   : i> GpuWork per_swap render_passes=66.9 rp_mpix=49.2 draws=586.6 dispatches=127.0 barriers=130.0 copies=59.0 clears=12.0 hoisted_uploads=8.6 uploaded_kib=379.0 verified_kib=756.0 coarse_draws=0.0 coarse_eligible=25.9
12-14 13:10:00.002  1000  1001 I xenia   : i> GpuTime per_swap total=1.8ms glue=0.4ms (dispatch=0.2ms/127 copy=0.1ms/59)
12-14 13:10:00.003  1000  1001 I xenia   : i> GpuCat per_swap guest=0.80ms/40.3 transfer=0.30ms/13.6 other=0.10ms/13.0
12-14 13:10:00.004  1000  1001 I xenia   : i> GpuXferSplit per_swap transfer_only=0.10ms/8.0 shared_with_guest_draws=0.20ms/5.6 transfer_draws=13.6 guest_draws_in_transfer_passes=12.0
12-14 13:10:05.000  1000  1001 I xenia   : i> SwapSummary dt_ms=5000 swaps=241 (+141) refreshed=241 (+141) swap_fps=28.20 pipelines live=180 placeholders=0 null=0 queued=0 busy=0 deferred=0 warming=0
12-14 13:10:05.001  1000  1001 I xenia   : i> GpuWork per_swap render_passes=66.9 rp_mpix=49.2 draws=586.6 dispatches=127.0 barriers=130.0 copies=59.0 clears=12.0 hoisted_uploads=8.6 uploaded_kib=379.0 verified_kib=756.0 coarse_draws=0.0 coarse_eligible=25.9
12-14 13:10:05.002  1000  1001 I xenia   : i> GpuTime per_swap total=1.8ms glue=0.4ms (dispatch=0.2ms/127 copy=0.1ms/59)
12-14 13:10:05.003  1000  1001 I xenia   : i> GpuCat per_swap guest=0.80ms/40.3 transfer=0.30ms/13.6 other=0.10ms/13.0
12-14 13:10:05.004  1000  1001 I xenia   : i> GpuXferSplit per_swap transfer_only=0.10ms/8.0 shared_with_guest_draws=0.20ms/5.6 transfer_draws=13.6 guest_draws_in_transfer_passes=12.0
"""


class OdinPerfModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_parses_utf8_utf16_and_neutralizes_stencil_export_inflation(self):
        utf8_log = self.root / "reach_utf8.log"
        utf16_log = self.root / "reach_utf16.log"
        utf8_log.write_text(SAMPLE_REACH_AVD_LOG, encoding="utf-8")
        utf16_log.write_text(SAMPLE_REACH_AVD_LOG, encoding="utf-16")

        rep8 = opm.predict_log(utf8_log, discard_first=0)
        rep16 = opm.predict_log(utf16_log, discard_first=0)
        self.assertEqual(rep8["predicted_gpu_ms_680mhz"], rep16["predicted_gpu_ms_680mhz"])
        self.assertTrue(rep8["ok"])
        self.assertEqual(rep8["model_mode"], "cat_physics")
        # Warmup interval (+3 swaps, live jumping) must be filtered out automatically.
        self.assertEqual(rep8["intervals_used"], 2)
        # Physical Odin2 Portal gameplay_hud was 38.58 ms (25.55-26.34 FPS) even though
        # AVD had 292.7 transfer_draws instead of 43.0 and only ran at 10 FPS!
        self.assertAlmostEqual(rep8["predicted_gpu_ms_680mhz"], 38.0, delta=1.0)
        self.assertAlmostEqual(rep8["predicted_fps"], 26.3, delta=0.8)
        self.assertTrue(rep8["gpu_bound"])
        self.assertEqual(rep8["top_bottleneck"], "guest_3d_draws")
        self.assertAlmostEqual(rep8["workload_per_swap"]["guest_draws"], 2800.4, delta=0.5)
        self.assertEqual(rep8["workload_per_swap"]["coarse_effective"], 1255.9)

    def test_predicts_cross_engine_downpour_headroom(self):
        dp_log = self.root / "downpour.log"
        dp_log.write_text(SAMPLE_DOWNPOUR_AVD_LOG, encoding="utf-8")
        rep = opm.predict_log(dp_log)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["model_mode"], "cat_physics")
        # Physical Odin2 Portal Downpour title was 18.34 ms @ 680 MHz (29.8 FPS).
        self.assertAlmostEqual(rep["predicted_gpu_ms_680mhz"], 17.2, delta=1.5)
        self.assertEqual(rep["predicted_fps"], 30.0)
        self.assertFalse(rep["gpu_bound"])
        self.assertGreater(rep["gpu_headroom_ms"], 14.0)

    def test_gpuwork_fallback_tracks_upload_reduction_delta(self):
        a2 = {
            "has_gpuwork": True, "has_cat": False,
            "render_passes": 139.83, "draws": 2850.0,
            "dispatches": 57.9, "copies": 52.28, "hoisted_uploads": 258.27,
        }
        b2 = {
            "has_gpuwork": True, "has_cat": False,
            "render_passes": 138.49, "draws": 2850.0,
            "dispatches": 57.9, "copies": 41.09, "hoisted_uploads": 31.20,
        }
        pa = opm.predict_interval(a2)
        pb = opm.predict_interval(b2)
        self.assertEqual(pa["model_mode"], "gpuwork_fallback")
        delta_pct = 100.0 * (pb["predicted_uncapped_fps"] - pa["predicted_uncapped_fps"]) / pa["predicted_uncapped_fps"]
        self.assertGreater(delta_pct, 2.5)
        self.assertLess(delta_pct, 6.0)

    def test_excludes_compiling_intervals_when_steady_exist(self):
        mixed = (
            "I xenia : i> SwapSummary dt_ms=5000 swaps=50 (+50) refreshed=50 (+50) swap_fps=10.0 pipelines live=180 placeholders=3 null=0 queued=2 busy=1\n"
            "I xenia : i> GpuWork per_swap render_passes=140 draws=2850 dispatches=58 copies=41 hoisted_uploads=31\n"
            "I xenia : i> SwapSummary dt_ms=5000 swaps=180 (+130) refreshed=180 (+130) swap_fps=26.0 pipelines live=180 placeholders=0 null=0 queued=0 busy=0\n"
            "I xenia : i> GpuWork per_swap render_passes=67 draws=580 dispatches=127 copies=59 hoisted_uploads=8\n"
            "I xenia : i> SwapSummary dt_ms=5000 swaps=310 (+130) refreshed=310 (+130) swap_fps=26.0 pipelines live=180 placeholders=0 null=0 queued=0 busy=0\n"
            "I xenia : i> GpuWork per_swap render_passes=67 draws=580 dispatches=127 copies=59 hoisted_uploads=8\n"
        )
        log = self.root / "mixed.log"
        log.write_text(mixed, encoding="utf-8")
        rep = opm.predict_log(log, discard_first=0)
        self.assertEqual(rep["intervals_used"], 2)
        self.assertTrue(any("Excluded 1 shader-compilation" in w for w in rep["warnings"]))

    def test_compare_gameplay_optional_odin_estimate(self):
        from test_compare_gameplay import ComparisonTests
        helper = ComparisonTests()
        helper.root = self.root
        a = helper.capture(1, apk="a", frames=20, seconds=1)
        b = helper.capture(2, apk="b", frames=22, seconds=1)
        (a / "measure.log").write_text(SAMPLE_REACH_AVD_LOG, encoding="utf-8")
        (b / "measure.log").write_text(SAMPLE_DOWNPOUR_AVD_LOG, encoding="utf-8")
        base = compare_gameplay.compare([a], [b], "presented")
        self.assertNotIn("odin2_portal_estimate", base)
        est = compare_gameplay.compare([a], [b], "presented", include_odin_estimate=True)
        self.assertIn("odin2_portal_estimate", est)
        self.assertLess(
            est["odin2_portal_estimate"]["after"]["predicted_gpu_ms_680mhz"],
            est["odin2_portal_estimate"]["before"]["predicted_gpu_ms_680mhz"],
        )


if __name__ == "__main__":
    unittest.main()
