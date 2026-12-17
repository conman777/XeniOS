"""Predict AYN Odin2 Portal (Adreno 740 @ 680 MHz) GPU time, FPS, and bottlenecks
from PC Android Emulator (AVD) or device XeniOS diagnostic logs.

Primary mode (`cat_physics`, requires `vulkan_gpu_timing=true` + `halo_android_diagnostics=true`):
Uses 100% host-GPU-extension-invariant counters (`GpuCat` pass categories +
`guest_draws = draws - transfer_draws` from `GpuXferSplit` + `dispatches` +
`copies` + `hoisted_uploads`). This eliminates the NVIDIA/gfxstream
`VK_EXT_shader_stencil_export` fallback bias (which inflates `transfer_draws` 8x
and shifts passes between draw-count buckets on AVD) while preserving 97-99.7%
counter parity with the physical Odin2 Portal.

Fallback mode (`gpuwork_fallback`, works when `vulkan_gpu_timing=false`):
Uses `GpuWork per_swap` counters alone (`render_passes`, `draws`, `dispatches`,
`copies`, `hoisted_uploads`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics
from typing import Iterable, Sequence

# Calibrated from 25 clean Adreno 740 vulkan_gpu_timing=true intervals across
# 5 physical Odin2 Portal scenes (Halo: Reach gameplay_hud, pink_grass, armory,
# menu; Silent Hill: Downpour title) normalized to 680 MHz max GPU clock, plus
# the matched untouched A2->B2 upload-reduction A/B delta on gameplay_hud.
# Leave-One-Scene-Out cross-validation on physical Odin2 Portal:
#   cat_physics:      1.76 ms / 0.85 FPS MAE (unseen game Downpour: -1.0 ms; gameplay_hud: +0.0 ms)
#   gpuwork_fallback: 2.01 ms / 0.98 FPS MAE (works when vulkan_gpu_timing=false)
DEFAULT_ODIN2_PORTAL_WEIGHTS = {
    "target_device": "AYN Odin2 Portal (Adreno 740 @ 680 MHz)",
    "gpu_clock_mhz": 680.0,
    "cat_physics": {
        "guest_pass_ms": 0.0766,
        "guest_draw_ms": 0.00828,
        "transfer_pass_ms": 0.1102,
        "other_pass_ms": 0.0409,
        "dispatch_ms": 0.0459,
        "copy_ms": 0.0241,
        "hoisted_upload_ms": 0.0058,
    },
    "gpuwork_fallback": {
        "render_pass_ms": 0.05805,
        "draw_ms": 0.00954,
        "dispatch_ms": 0.0459,
        "copy_ms": 0.0241,
        "hoisted_upload_ms": 0.0058,
    },
}

_SWAP_RE = re.compile(
    r"SwapSummary\s+dt_ms=(\d+)\s+swaps=(\d+)\s+\(\+(\d+)\)\s+"
    r"refreshed=(\d+)\s+\(\+(\d+)\)\s+swap_fps=([0-9.]+)"
)
_PIPELINES_LIVE_RE = re.compile(r"pipelines\s+live=(\d+)")
_COMP_RE = re.compile(
    r"placeholders=(\d+)\s+null=(\d+)\s+queued=(\d+)\s+busy=(\d+)"
)
_WARM_RE = re.compile(r"\bwarming=(\d+)")
_GPUWORK_KEYS = (
    "render_passes",
    "rp_mpix",
    "draws",
    "dispatches",
    "barriers",
    "copies",
    "clears",
    "hoisted_uploads",
    "uploaded_kib",
    "verified_kib",
    "coarse_draws",
    "coarse_eligible",
)
_GPUTIME_RE = re.compile(
    r"GpuTime per_swap\s+total=([0-9.]+)ms\s+glue=([0-9.]+)ms\s+"
    r"\(dispatch=([0-9.]+)ms/([0-9.]+)\s+copy=([0-9.]+)ms/([0-9.]+)\)"
)
_GPUTIME_TOTAL_RE = re.compile(r"GpuTime per_swap\s+total=([0-9.]+)ms")
_GPUCAT_RE = re.compile(
    r"GpuCat per_swap\s+guest=([0-9.]+)ms/([0-9.]+)\s+"
    r"transfer=([0-9.]+)ms/([0-9.]+)\s+other=([0-9.]+)ms/([0-9.]+)"
)
_GPUXFER_RE = re.compile(
    r"GpuXferSplit per_swap\s+transfer_only=([0-9.]+)ms/([0-9.]+)\s+"
    r"shared_with_guest_draws=([0-9.]+)ms/([0-9.]+)\s+"
    r"transfer_draws=([0-9.]+)\s+guest_draws_in_transfer_passes=([0-9.]+)"
)


def read_text_auto(path: Path) -> str:
    """Read UTF-8, UTF-8-SIG, or UTF-16LE/BE (PowerShell `>`) logs cleanly."""
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    return raw.decode("utf-8", errors="replace")


def parse_xenia_log_text(text: str) -> list[dict]:
    """Parse SwapSummary + GpuWork + GpuTime + GpuCat + GpuXferSplit intervals."""
    intervals: list[dict] = []
    current: dict | None = None

    def flush():
        nonlocal current
        if current is not None:
            intervals.append(current)
            current = None

    for line in text.splitlines():
        m = _SWAP_RE.search(line)
        if m:
            flush()
            compiling = False
            mc = _COMP_RE.search(line)
            if mc:
                compiling = (
                    int(mc.group(1)) + int(mc.group(3)) + int(mc.group(4))
                ) > 0
            mw = _WARM_RE.search(line)
            if mw and int(mw.group(1)) > 0:
                compiling = True
            mp = _PIPELINES_LIVE_RE.search(line)
            dt_ms = int(m.group(1))
            refreshed_delta = int(m.group(5))
            current = {
                "dt_ms": dt_ms,
                "swaps_total": int(m.group(2)),
                "swaps_delta": int(m.group(3)),
                "refreshed_total": int(m.group(4)),
                "refreshed_delta": refreshed_delta,
                "swap_fps": float(m.group(6)),
                "refresh_fps": (1000.0 * refreshed_delta / dt_ms)
                if dt_ms > 0
                else 0.0,
                "pipelines_live": int(mp.group(1)) if mp else None,
                "compiling": compiling,
                "has_gpuwork": False,
                "has_cat": False,
                "has_xfersplit": False,
            }
            continue

        if current is None:
            continue

        if "GpuWork per_swap" in line:
            current["has_gpuwork"] = True
            for key in _GPUWORK_KEYS:
                mk = re.search(rf"\b{key}=([0-9.]+)", line)
                if mk:
                    current[key] = float(mk.group(1))
            continue

        if "GpuTime per_swap" in line:
            mg = _GPUTIME_RE.search(line)
            if mg:
                current["measured_gpu_ms"] = float(mg.group(1))
                current["measured_glue_ms"] = float(mg.group(2))
                current["ms_dispatch"] = float(mg.group(3))
                current["n_dispatch"] = float(mg.group(4))
                current["ms_copy"] = float(mg.group(5))
                current["n_copy"] = float(mg.group(6))
            else:
                mt = _GPUTIME_TOTAL_RE.search(line)
                if mt:
                    current["measured_gpu_ms"] = float(mt.group(1))
            continue

        if "GpuCat per_swap" in line:
            mc = _GPUCAT_RE.search(line)
            if mc:
                current["has_cat"] = True
                current["ms_guest_passes"] = float(mc.group(1))
                current["n_guest_passes"] = float(mc.group(2))
                current["ms_transfer_passes"] = float(mc.group(3))
                current["n_transfer_passes"] = float(mc.group(4))
                current["ms_other_passes"] = float(mc.group(5))
                current["n_other_passes"] = float(mc.group(6))
            continue

        if "GpuXferSplit per_swap" in line:
            mx = _GPUXFER_RE.search(line)
            if mx:
                current["has_xfersplit"] = True
                current["ms_transfer_only"] = float(mx.group(1))
                current["n_transfer_only"] = float(mx.group(2))
                current["ms_shared_passes"] = float(mx.group(3))
                current["n_shared_passes"] = float(mx.group(4))
                current["transfer_draws"] = float(mx.group(5))
                current["guest_draws_in_transfer_passes"] = float(mx.group(6))

    flush()
    return intervals


def parse_xenia_log(path: Path) -> list[dict]:
    return parse_xenia_log_text(read_text_auto(Path(path)))


def select_steady_intervals(
    intervals: Sequence[dict],
    discard_first: int = 1,
    min_swaps_delta: int = 10,
) -> tuple[list[dict], list[str]]:
    """Drop partial/warmup intervals and prefer shader-warmed steady intervals."""
    warnings: list[str] = []
    usable = [iv for iv in intervals if iv.get("has_gpuwork") and iv.get("swaps_delta", 0) >= 1]
    if not usable:
        return [], ["No GpuWork per_swap intervals found. Enable halo_android_diagnostics=true and log_level=2."]

    if len(usable) > discard_first:
        usable = usable[discard_first:]

    # Drop post-restore/loading stall intervals with very few swaps (e.g., +1 to +9 swaps
    # while initial shaders compile after a .xes restore).
    ramped = [iv for iv in usable if iv.get("swaps_delta", 0) >= min_swaps_delta]
    if ramped and len(ramped) < len(usable):
        warnings.append(
            f"Excluded {len(usable) - len(ramped)} low-swap warmup/stall interval(s) "
            f"(swaps_delta < {min_swaps_delta})."
        )
        usable = ramped

    compiling_count = sum(1 for iv in usable if iv.get("compiling"))
    clean = [iv for iv in usable if not iv.get("compiling")]
    if compiling_count:
        if clean:
            warnings.append(
                f"Excluded {compiling_count} shader-compilation interval(s); "
                f"using {len(clean)} steady-state interval(s)."
            )
            usable = clean
        else:
            warnings.append(
                "Shader compilation was active in every interval; prediction may overestimate steady-state GPU time."
            )
    return usable, warnings


def predict_interval(
    sample: dict,
    weights: dict = DEFAULT_ODIN2_PORTAL_WEIGHTS,
    guest_cap_fps: float = 30.0,
) -> dict:
    """Predict Odin2 Portal (Adreno 740 @ 680 MHz) frame time and bottlenecks for one interval."""
    draws = float(sample.get("draws", 0.0))
    rp = float(sample.get("render_passes", 0.0))
    dispatches = float(sample.get("dispatches", sample.get("n_dispatch", 0.0)))
    copies = float(sample.get("copies", sample.get("n_copy", 0.0)))
    hoisted = float(sample.get("hoisted_uploads", 0.0))
    coarse_hw = float(sample.get("coarse_draws", 0.0))
    coarse_elig = float(sample.get("coarse_eligible", 0.0))
    coarse_effective = coarse_hw if coarse_hw > 0.0 else coarse_elig
    xfer_draws = float(sample.get("transfer_draws", 0.0))
    guest_draws = max(0.0, draws - xfer_draws)

    if sample.get("has_cat"):
        w = weights["cat_physics"]
        n_guest = float(sample.get("n_guest_passes", 0.0))
        n_xfer = float(sample.get("n_transfer_passes", 0.0))
        n_other = float(sample.get("n_other_passes", 0.0))

        ms_draws = w["guest_draw_ms"] * guest_draws
        ms_gpass = w["guest_pass_ms"] * n_guest
        ms_xfer = w["transfer_pass_ms"] * n_xfer
        ms_disp = w["dispatch_ms"] * dispatches
        ms_misc = (
            w["other_pass_ms"] * n_other
            + w["copy_ms"] * copies
            + w["hoisted_upload_ms"] * hoisted
        )
        total_ms = ms_draws + ms_gpass + ms_xfer + ms_disp + ms_misc
        mode = "cat_physics"
        breakdown = {
            "guest_3d_draws": round(ms_draws, 3),
            "guest_render_passes": round(ms_gpass, 3),
            "edram_transfers": round(ms_xfer, 3),
            "compute_dispatches": round(ms_disp, 3),
            "copies_clears_uploads": round(ms_misc, 3),
        }
    else:
        w = weights["gpuwork_fallback"]
        ms_rp = w["render_pass_ms"] * rp
        ms_draws = w["draw_ms"] * guest_draws
        ms_disp = w["dispatch_ms"] * dispatches
        ms_copy_upload = w["copy_ms"] * copies + w["hoisted_upload_ms"] * hoisted
        total_ms = ms_rp + ms_draws + ms_disp + ms_copy_upload
        mode = "gpuwork_fallback"
        breakdown = {
            "draw_shading": round(ms_draws, 3),
            "render_pass_overhead": round(ms_rp, 3),
            "compute_dispatches": round(ms_disp, 3),
            "copies_and_uploads": round(ms_copy_upload, 3),
        }

    total_ms = max(0.1, total_ms)
    uncapped_fps = 1000.0 / total_ms
    capped_fps = min(guest_cap_fps, uncapped_fps) if guest_cap_fps > 0 else uncapped_fps
    headroom_ms = (1000.0 / guest_cap_fps - total_ms) if guest_cap_fps > 0 else 0.0
    top_name, top_ms = max(breakdown.items(), key=lambda kv: kv[1])
    top_share = 100.0 * top_ms / total_ms if total_ms > 0 else 0.0

    return {
        "model_mode": mode,
        "predicted_gpu_ms_680mhz": round(total_ms, 2),
        "predicted_uncapped_fps": round(uncapped_fps, 2),
        "predicted_fps": round(capped_fps, 2),
        "guest_cap_fps": guest_cap_fps,
        "gpu_headroom_ms": round(headroom_ms, 2),
        "gpu_bound": bool(guest_cap_fps > 0 and uncapped_fps < guest_cap_fps),
        "breakdown_ms": breakdown,
        "top_bottleneck": top_name,
        "top_bottleneck_share_pct": round(top_share, 1),
        "guest_draws": round(guest_draws, 1),
        "coarse_effective_draws": round(coarse_effective, 1),
    }


def predict_log(
    path: Path,
    weights: dict = DEFAULT_ODIN2_PORTAL_WEIGHTS,
    guest_cap_fps: float = 30.0,
    discard_first: int = 1,
) -> dict:
    """Aggregate clean steady-state intervals from a log and predict Odin2 Portal performance."""
    intervals = parse_xenia_log(path)
    steady, warnings = select_steady_intervals(intervals, discard_first=discard_first)
    if not steady:
        return {
            "log": str(path),
            "ok": False,
            "intervals_total": len(intervals),
            "intervals_used": 0,
            "warnings": warnings,
        }

    preds = [predict_interval(iv, weights=weights, guest_cap_fps=guest_cap_fps) for iv in steady]
    modes = {p["model_mode"] for p in preds}
    mode = "cat_physics" if modes == {"cat_physics"} else "gpuwork_fallback"
    if mode != "cat_physics":
        warnings.append(
            "GpuCat/GpuXferSplit counters missing (vulkan_gpu_timing=false); using GpuWork-only fallback model."
        )

    total_swaps = sum(iv["swaps_delta"] for iv in steady)

    def wmean(values: Iterable[float]) -> float:
        return sum(v * iv["swaps_delta"] for v, iv in zip(values, steady)) / max(1, total_swaps)

    pred_ms = wmean(p["predicted_gpu_ms_680mhz"] for p in preds)
    uncapped_fps = 1000.0 / max(0.1, pred_ms)
    capped_fps = min(guest_cap_fps, uncapped_fps) if guest_cap_fps > 0 else uncapped_fps
    headroom_ms = (1000.0 / guest_cap_fps - pred_ms) if guest_cap_fps > 0 else 0.0

    keys = list(preds[0]["breakdown_ms"].keys())
    breakdown = {
        k: round(wmean(p["breakdown_ms"].get(k, 0.0) for p in preds), 2)
        for k in keys
    }
    top_name, top_ms = max(breakdown.items(), key=lambda kv: kv[1])
    top_share = 100.0 * top_ms / max(0.1, pred_ms)

    host_ms_vals = [iv["measured_gpu_ms"] for iv in steady if "measured_gpu_ms" in iv]
    workload = {
        "render_passes": round(wmean(iv.get("render_passes", 0.0) for iv in steady), 1),
        "guest_passes": round(wmean(iv.get("n_guest_passes", 0.0) for iv in steady), 1),
        "transfer_passes": round(wmean(iv.get("n_transfer_passes", 0.0) for iv in steady), 1),
        "other_passes": round(wmean(iv.get("n_other_passes", 0.0) for iv in steady), 1),
        "rp_mpix": round(wmean(iv.get("rp_mpix", 0.0) for iv in steady), 1),
        "draws": round(wmean(iv.get("draws", 0.0) for iv in steady), 1),
        "guest_draws": round(wmean(p["guest_draws"] for p in preds), 1),
        "transfer_draws": round(wmean(iv.get("transfer_draws", 0.0) for iv in steady), 1),
        "dispatches": round(wmean(iv.get("dispatches", 0.0) for iv in steady), 1),
        "barriers": round(wmean(iv.get("barriers", 0.0) for iv in steady), 1),
        "copies": round(wmean(iv.get("copies", 0.0) for iv in steady), 1),
        "hoisted_uploads": round(wmean(iv.get("hoisted_uploads", 0.0) for iv in steady), 1),
        "uploaded_kib": round(wmean(iv.get("uploaded_kib", 0.0) for iv in steady), 1),
        "verified_kib": round(wmean(iv.get("verified_kib", 0.0) for iv in steady), 1),
        "coarse_draws": round(wmean(iv.get("coarse_draws", 0.0) for iv in steady), 1),
        "coarse_eligible": round(wmean(iv.get("coarse_eligible", 0.0) for iv in steady), 1),
        "coarse_effective": round(wmean(p["coarse_effective_draws"] for p in preds), 1),
    }

    return {
        "log": str(path),
        "ok": True,
        "target_device": weights["target_device"],
        "model_mode": mode,
        "intervals_total": len(intervals),
        "intervals_used": len(steady),
        "source_swap_fps": round(wmean(iv["swap_fps"] for iv in steady), 2),
        "source_refresh_fps": round(wmean(iv["refresh_fps"] for iv in steady), 2),
        "source_measured_gpu_ms": round(statistics.mean(host_ms_vals), 2) if host_ms_vals else None,
        "predicted_gpu_ms_680mhz": round(pred_ms, 2),
        "predicted_uncapped_fps": round(uncapped_fps, 2),
        "predicted_fps": round(capped_fps, 2),
        "guest_cap_fps": guest_cap_fps,
        "gpu_headroom_ms": round(headroom_ms, 2),
        "gpu_bound": bool(guest_cap_fps > 0 and uncapped_fps < guest_cap_fps),
        "breakdown_ms": breakdown,
        "top_bottleneck": top_name,
        "top_bottleneck_share_pct": round(top_share, 1),
        "workload_per_swap": workload,
        "warnings": warnings,
    }


def calibrate_weights(
    labeled_scenes: Sequence[dict],
    target_clock_mhz: float = 680.0,
    hoisted_upload_ms: float = 0.0058,
) -> dict:
    """Fit clock-normalized, extension-invariant Adreno-740 physics weights and run LOSO CV."""
    rows = []
    for entry in labeled_scenes:
        clk = float(entry.get("gpu_clock_mhz", target_clock_mhz))
        min_swaps = int(entry.get("min_swaps", 0))
        ivs = parse_xenia_log(Path(entry["log"]))
        steady, _ = select_steady_intervals(ivs, discard_first=0, min_swaps_delta=1)
        for iv in steady:
            if not iv.get("has_cat") or "measured_gpu_ms" not in iv:
                continue
            if iv["swaps_total"] < min_swaps:
                continue
            scale = clk / target_clock_mhz
            row = dict(iv)
            row["scene"] = entry["scene"]
            row["total_norm"] = iv["measured_gpu_ms"] * scale
            row["disp_norm"] = iv["ms_dispatch"] * scale
            row["copy_norm"] = iv["ms_copy"] * scale
            row["guest_norm"] = iv["ms_guest_passes"] * scale
            row["xfer_norm"] = iv["ms_transfer_passes"] * scale
            row["other_norm"] = iv["ms_other_passes"] * scale
            rows.append(row)

    if len({r["scene"] for r in rows}) < 2:
        raise ValueError("Need at least 2 scenes with GpuCat/GpuTime samples to calibrate.")

    def fit_subset(subset: list[dict]) -> dict:
        w_xfer = statistics.median(r["xfer_norm"] / r["n_transfer_passes"] for r in subset if r["n_transfer_passes"] > 0)
        w_other = statistics.median(r["other_norm"] / r["n_other_passes"] for r in subset if r["n_other_passes"] > 0)
        w_disp = statistics.median(r["disp_norm"] / r["dispatches"] for r in subset if r.get("dispatches", 0) > 0)
        w_copy = statistics.median(r["copy_norm"] / r["copies"] for r in subset if r.get("copies", 0) > 0)

        by_scene: dict[str, list[dict]] = {}
        for r in subset:
            by_scene.setdefault(r["scene"], []).append(r)

        gx1, gx2, gy = [], [], []
        fx1, fx2, fy = [], [], []
        for srs in by_scene.values():
            gx1.append(statistics.mean(r["n_guest_passes"] for r in srs))
            gx2.append(statistics.mean(max(0.0, r["draws"] - r.get("transfer_draws", 0.0)) for r in srs))
            gy.append(statistics.mean(r["guest_norm"] for r in srs))
            fx1.append(statistics.mean(r["render_passes"] for r in srs))
            fx2.append(statistics.mean(r["draws"] for r in srs))
            fy.append(
                statistics.mean(
                    r["total_norm"]
                    - (w_disp * r["dispatches"] + w_copy * r["copies"] + hoisted_upload_ms * r.get("hoisted_uploads", 0.0))
                    for r in srs
                )
            )

        def ols2(x1: list[float], x2: list[float], y: list[float], default: tuple[float, float]) -> tuple[float, float]:
            a11 = sum(u * u for u in x1)
            a12 = sum(u * v for u, v in zip(x1, x2))
            a22 = sum(v * v for v in x2)
            b1 = sum(u * t for u, t in zip(x1, y))
            b2 = sum(v * t for v, t in zip(x2, y))
            det = a11 * a22 - a12 * a12
            if abs(det) <= 1e-9:
                return default
            return max(0.0, (b1 * a22 - b2 * a12) / det), max(0.0, (a11 * b2 - a12 * b1) / det)

        w_gpass, w_gdraw = ols2(gx1, gx2, gy, (0.0766, 0.00828))
        w_rp, w_dr = ols2(fx1, fx2, fy, (0.05805, 0.00954))

        return {
            "target_device": f"Calibrated Adreno @ {target_clock_mhz:.0f} MHz",
            "gpu_clock_mhz": target_clock_mhz,
            "cat_physics": {
                "guest_pass_ms": round(w_gpass, 4),
                "guest_draw_ms": round(w_gdraw, 5),
                "transfer_pass_ms": round(w_xfer, 4),
                "other_pass_ms": round(w_other, 4),
                "dispatch_ms": round(w_disp, 4),
                "copy_ms": round(w_copy, 4),
                "hoisted_upload_ms": round(hoisted_upload_ms, 4),
            },
            "gpuwork_fallback": {
                "render_pass_ms": round(w_rp, 5),
                "draw_ms": round(w_dr, 5),
                "dispatch_ms": round(w_disp, 4),
                "copy_ms": round(w_copy, 4),
                "hoisted_upload_ms": round(hoisted_upload_ms, 4),
            },
        }

    loso = []
    for hold in sorted({r["scene"] for r in rows}):
        tr = [r for r in rows if r["scene"] != hold]
        te = [r for r in rows if r["scene"] == hold]
        w = fit_subset(tr)
        preds = [predict_interval(r, weights=w) for r in te]
        act_ms = statistics.mean(r["total_norm"] for r in te)
        pre_ms = statistics.mean(p["predicted_gpu_ms_680mhz"] for p in preds)
        act_fps = statistics.mean(r["swap_fps"] for r in te)
        pre_fps = statistics.mean(p["predicted_fps"] for p in preds)
        loso.append({
            "scene": hold,
            "actual_gpu_ms_680mhz": round(act_ms, 2),
            "predicted_gpu_ms_680mhz": round(pre_ms, 2),
            "error_ms": round(pre_ms - act_ms, 2),
            "actual_fps": round(act_fps, 2),
            "predicted_fps": round(pre_fps, 2),
            "error_fps": round(pre_fps - act_fps, 2),
        })

    return {
        "weights": fit_subset(rows),
        "loso_cv": loso,
        "loso_mae_ms": round(statistics.mean(abs(x["error_ms"]) for x in loso), 2),
        "loso_mae_fps": round(statistics.mean(abs(x["error_fps"]) for x in loso), 2),
    }


def _find_log_in_target(target: Path) -> Path:
    if target.is_dir():
        for name in ("measure.log", "full.log", "xenia.log", "logcat.txt"):
            cand = target / name
            if cand.is_file():
                return cand
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="Single XeniOS log file or capture directory.")
    parser.add_argument("--logs", nargs="+", type=Path, help="Multiple logs or capture directories.")
    parser.add_argument("--calibrate", type=Path, help="JSON manifest of labeled Odin2 Portal logs.")
    parser.add_argument("--weights", type=Path, help="Optional JSON weights file overriding built-in Odin2 Portal weights.")
    parser.add_argument("--guest-cap-fps", type=float, default=30.0, help="Guest vblank FPS cap (default 30; 0 for uncapped).")
    parser.add_argument("--discard-first", type=int, default=1, help="Initial intervals to drop (default 1).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    weights = DEFAULT_ODIN2_PORTAL_WEIGHTS
    if args.weights:
        loaded = json.loads(args.weights.read_text(encoding="utf-8-sig"))
        weights = loaded.get("weights", loaded)

    if args.calibrate:
        manifest = json.loads(args.calibrate.read_text(encoding="utf-8-sig"))
        res = calibrate_weights(manifest)
        print(json.dumps(res, indent=2))
        return 0

    targets: list[Path] = []
    if args.log:
        targets.append(_find_log_in_target(args.log))
    if args.logs:
        targets.extend(_find_log_in_target(p) for p in args.logs)
    if not targets:
        parser.error("Provide --log, --logs, or --calibrate.")

    reports = [
        predict_log(t, weights=weights, guest_cap_fps=args.guest_cap_fps, discard_first=args.discard_first)
        for t in targets
    ]
    if args.json:
        print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))
        return 0

    for rep in reports:
        if not rep["ok"]:
            print(f"{rep['log']}: NO DATA ({'; '.join(rep['warnings'])})")
            continue
        wl = rep["workload_per_swap"]
        print(
            f"{Path(rep['log']).parent.name}/{Path(rep['log']).name} "
            f"[{rep['model_mode']}, n={rep['intervals_used']}] -> "
            f"Odin2 Pred: {rep['predicted_gpu_ms_680mhz']:5.1f} ms "
            f"({rep['predicted_fps']:4.1f} FPS @ cap {rep['guest_cap_fps']:.0f}, "
            f"uncapped {rep['predicted_uncapped_fps']:4.1f} FPS) | "
            f"Top: {rep['top_bottleneck']} ({rep['top_bottleneck_share_pct']:.0f}%) | "
            f"rp={wl['render_passes']:.0f} gdraws={wl['guest_draws']:.0f} "
            f"disp={wl['dispatches']:.0f} coarse={wl['coarse_effective']:.0f}"
        )
        for w in rep["warnings"]:
            print(f"  WARN: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
