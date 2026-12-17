"""Compare matched Measure-AndroidGameplay.ps1 capture folders on one device."""

import argparse
import json
import math
from pathlib import Path
import re

import odin_perf_model


def read_capture(directory, metric):
    folder = Path(directory)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8-sig"))
    stats = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    device = meta["Device"]
    if not all(device.get(k) for k in ("ro.product.model", "ro.build.fingerprint",
                                       "PageSize", "AppAbi", "Display")):
        raise ValueError(f"{folder}: missing device or app ABI information")
    for field in ("Serial", "Scene", "Package", "PidBefore", "StartedUtc"):
        if not str(meta.get(field) or "").strip():
            raise ValueError(f"{folder}: missing {field}")
    if meta["PidBefore"] != meta["PidAfter"]:
        raise ValueError(f"{folder}: app restarted")
    hashes = meta["ApkSha256"]
    if not isinstance(hashes, list) or not hashes or not all(
            re.fullmatch(r"[a-fA-F0-9]{64}", h) for h in hashes):
        raise ValueError(f"{folder}: missing installed APK hash")
    meta["ApkSha256"] = sorted(h.upper() for h in hashes)
    intervals = []
    if metric == "presented":
        values = (folder / "present-times-ns.txt").read_text().splitlines()
        stamps = [int(s) for s in values]
        intervals = [b - a for a, b in zip(stamps, stamps[1:])]
        frames = len(intervals)
        if (not frames or stamps[0] <= 0 or stamps[-1] >= 2**63 - 1 or
                min(intervals) <= 0 or
                frames != stats.get("Presentation", stats)["PresentedFrames"]):
            raise ValueError(f"{folder}: invalid or incomplete presentation timestamps")
        elapsed = stamps[-1] - stamps[0]
        if elapsed < meta["RequestedSeconds"] * 10**9:
            raise ValueError(f"{folder}: incomplete presentation window")
    else:
        if stats["CounterGaps"]:
            raise ValueError(f"{folder}: missing swap summaries")
        frames = stats["Refreshed"]
        elapsed = stats["MeasuredMilliseconds"] * 10**6
        if frames < 0 or elapsed <= 0:
            raise ValueError(f"{folder}: invalid refresh window")
    return meta, stats, frames, elapsed, intervals


def _find_capture_log(folder: Path):
    for name in ("measure.log", "full.log", "xenia.log", "logcat.txt"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def compare(before, after, metric="presented", include_odin_estimate=False):
    """Pool per-run intervals only. Wall-clock gaps between runs are excluded."""
    if metric not in ("presented", "refreshed") or not before or not after:
        raise ValueError("Provide both groups and one timing method")
    reference = {}
    captures = set()
    warnings = set()
    result = {"metric": metric}
    for label, folders in (("before", before), ("after", after)):
        all_times, runs = [], []
        frames, elapsed = 0, 0
        hashes = None
        for folder in folders:
            meta, stats, count, ns, times = read_capture(folder, metric)
            for key in ("Serial", "Package", "Scene", "Device"):
                if reference.setdefault(key, meta[key]) != meta[key]:
                    raise ValueError(f"{folder}: {key} differs between captures")
            if hashes is not None and hashes != meta["ApkSha256"]:
                raise ValueError(f"{label} group contains multiple builds")
            hashes = meta["ApkSha256"]
            if meta["StartedUtc"] in captures:
                raise ValueError(f"{folder}: duplicate capture")
            captures.add(meta["StartedUtc"])
            if stats.get("SamplesWithCompilation", 0):
                warnings.add("Shader compilation was active during a capture.")
            if stats.get("CounterGaps"):
                warnings.add("Internal log intervals are missing.")
            if "SamplesWithCompilation" not in stats:
                warnings.add("Shader warmup could not be verified.")
            all_times.extend(times)
            frames += count
            elapsed += ns
            runs.append({"utc": meta["StartedUtc"], "frames": count,
                         "seconds": round(ns / 1e9, 4), "fps": round(count * 1e9 / ns, 3)})
        group = {"apk_sha256": hashes, "runs": runs, "fps": frames * 1e9 / elapsed}
        if all_times:
            all_times.sort()
            for p in (50, 95, 99):
                index = math.ceil(len(all_times) * p / 100) - 1
                group[f"p{p}_ms"] = round(all_times[index] / 1e6, 3)
        result[label] = group
    if len(before) < 2 or len(after) < 2:
        warnings.add("Single run in at least one group. Repeat in both build orders.")
    if result["before"]["apk_sha256"] == result["after"]["apk_sha256"]:
        warnings.add("Both groups use the same installed build.")
    old = result["before"]["fps"]
    new = result["after"]["fps"]
    result["delta_percent"] = round(100 * (new - old) / old, 2) if old else None
    for label in ("before", "after"):
        result[label]["fps"] = round(result[label]["fps"], 3)
    result.update(scene=reference["Scene"], device=reference["Device"],
                  package=reference["Package"], warnings=sorted(warnings))
    if include_odin_estimate:
        estimate = {}
        for label, folders in (("before", before), ("after", after)):
            reports = []
            for folder in folders:
                log_path = _find_capture_log(Path(folder))
                if log_path is not None:
                    rep = odin_perf_model.predict_log(log_path)
                    if rep.get("ok"):
                        reports.append(rep)
            if reports:
                avg_ms = sum(r["predicted_gpu_ms_680mhz"] for r in reports) / len(reports)
                avg_fps = sum(r["predicted_fps"] for r in reports) / len(reports)
                avg_uncapped = sum(r["predicted_uncapped_fps"] for r in reports) / len(reports)
                estimate[label] = {
                    "runs_with_logs": len(reports),
                    "model_mode": reports[0]["model_mode"],
                    "predicted_gpu_ms_680mhz": round(avg_ms, 2),
                    "predicted_fps": round(avg_fps, 2),
                    "predicted_uncapped_fps": round(avg_uncapped, 2),
                    "top_bottleneck": reports[0]["top_bottleneck"],
                    "top_bottleneck_share_pct": reports[0]["top_bottleneck_share_pct"],
                }
        if "before" in estimate and "after" in estimate:
            b_ms = estimate["before"]["predicted_gpu_ms_680mhz"]
            a_ms = estimate["after"]["predicted_gpu_ms_680mhz"]
            b_u = estimate["before"]["predicted_uncapped_fps"]
            a_u = estimate["after"]["predicted_uncapped_fps"]
            estimate["predicted_gpu_ms_delta_percent"] = round(100 * (a_ms - b_ms) / b_ms, 2) if b_ms else None
            estimate["predicted_uncapped_fps_delta_percent"] = round(100 * (a_u - b_u) / b_u, 2) if b_u else None
        result["odin2_portal_estimate"] = estimate
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", nargs="+", type=Path, required=True)
    parser.add_argument("--after", nargs="+", type=Path, required=True)
    parser.add_argument("--metric", choices=("presented", "refreshed"), default="presented")
    parser.add_argument(
        "--odin-estimate",
        action="store_true",
        help="Also translate GpuWork/GpuTime logs to predicted Odin2 Portal (Adreno 740) ms and FPS.",
    )
    args = parser.parse_args()
    try:
        result = compare(args.before, args.after, args.metric,
                         include_odin_estimate=args.odin_estimate)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f"Cannot compare captures: {exc}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
