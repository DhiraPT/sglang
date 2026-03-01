#!/usr/bin/env python3
import argparse
import ast
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class VramSnapshot:
    used_mib: int | None
    free_mib: int | None


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_float(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def parse_int(text: str, pattern: str) -> int | None:
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def parse_data_profile(text: str) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "samples": None,
        "question_length": {},
        "tasks": {},
    }
    profile["samples"] = parse_int(text, r"Samples\s*:\s*(\d+)")

    qlen = re.search(
        r"Q length\s*:\s*min=(\d+),\s*max=(\d+),\s*mean=([0-9.]+),\s*median=([0-9.]+)",
        text,
    )
    if qlen:
        profile["question_length"] = {
            "min": int(qlen.group(1)),
            "max": int(qlen.group(2)),
            "mean": float(qlen.group(3)),
            "median": float(qlen.group(4)),
        }

    tm = re.search(r"Tasks\s*:\s*Counter\((\{.*\})\)", text)
    if tm:
        try:
            profile["tasks"] = ast.literal_eval(tm.group(1))
        except Exception:
            pass

    return profile


def parse_vram_snapshot(text: str) -> VramSnapshot:
    for line in text.splitlines():
        if "MiB" in line and "," in line and "memory.used" not in line:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                used = re.search(r"(\d+)\s*MiB", parts[0])
                free = re.search(r"(\d+)\s*MiB", parts[1])
                return VramSnapshot(
                    used_mib=int(used.group(1)) if used else None,
                    free_mib=int(free.group(1)) if free else None,
                )
    return VramSnapshot(used_mib=None, free_mib=None)


def split_benchmark_blocks(speed_text: str) -> list[str]:
    marker = "============ Serving Benchmark Result ============"
    parts = speed_text.split(marker)
    if len(parts) <= 1:
        return []
    return [p for p in parts[1:] if p.strip()]


def parse_metric_lines(block: str) -> dict[str, Any]:
    metric_keys = [
        "Max request concurrency",
        "Benchmark duration (s)",
        "Successful requests",
        "Request throughput (req/s)",
        "Input token throughput (tok/s)",
        "Output token throughput (tok/s)",
        "Peak output token throughput (tok/s)",
        "Peak concurrent requests",
        "Total token throughput (tok/s)",
        "Mean E2E Latency (ms)",
        "Median E2E Latency (ms)",
        "P90 E2E Latency (ms)",
        "P99 E2E Latency (ms)",
        "Mean TTFT (ms)",
        "Median TTFT (ms)",
        "P99 TTFT (ms)",
    ]

    result: dict[str, Any] = {}
    for key in metric_keys:
        m = re.search(rf"{re.escape(key)}:\s*([^\n]+)", block)
        if not m:
            continue
        raw = m.group(1).strip()
        if raw == "not set":
            result[key] = raw
            continue
        try:
            if "." in raw:
                result[key] = float(raw)
            else:
                result[key] = int(raw)
        except ValueError:
            result[key] = raw

    return result


def parse_speed_file(speed_text: str) -> dict[str, dict[str, Any]]:
    blocks = split_benchmark_blocks(speed_text)
    by_case: dict[str, dict[str, Any]] = {}

    for block in blocks:
        metrics = parse_metric_lines(block)
        concurrency = str(metrics.get("Max request concurrency", ""))
        case = None
        if concurrency == "1":
            case = "S1"
        elif concurrency == "8":
            case = "S8"
        elif concurrency == "not set":
            case = "Smax"
        if case:
            by_case[case] = metrics

    json_line_match = re.findall(r"\{\"S1\":\s*[-0-9.]+,\s*\"S8\":\s*[-0-9.]+,\s*\"Smax\":\s*[-0-9.]+\}", speed_text)
    if json_line_match:
        try:
            duration_summary = json.loads(json_line_match[-1])
            for case in ["S1", "S8", "Smax"]:
                by_case.setdefault(case, {})["Benchmark duration (s)"] = float(duration_summary[case])
        except Exception:
            pass

    return by_case


def extract_lightning_layers(model_config_text: str) -> dict[str, Any]:
    m = re.search(r"mixer_types:\s*(\[.*\])", model_config_text)
    if not m:
        return {"lightning_layers": [], "non_lightning_layers": []}

    try:
        mixer_types = ast.literal_eval(m.group(1))
    except Exception:
        return {"lightning_layers": [], "non_lightning_layers": []}

    lightning: list[int] = []
    non_lightning: list[int] = []
    for idx, val in enumerate(mixer_types):
        if isinstance(val, str) and "lightning" in val:
            lightning.append(idx)
        else:
            non_lightning.append(idx)

    return {
        "num_layers": len(mixer_types),
        "lightning_layers": lightning,
        "non_lightning_layers": non_lightning,
    }


def weighted_score(s1: float | None, s8: float | None, smax: float | None) -> float | None:
    if s1 is None or s8 is None or smax is None:
        return None
    return s1 * 0.4 + s8 * 0.3 + smax * 0.3


def build_markdown(report: dict[str, Any]) -> str:
    run_id = report["run_id"]
    acc = report["accuracy"]
    sp = report["speed"]
    phase0 = report["phase0_score"]
    vr = report["vram"]
    retry_note = report.get("retry_note", "")

    def f(value: Any, digits: int = 2) -> str:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    lines = [
        f"# Phase 0 Compiled Report ({run_id})",
        "",
        "## Baseline Summary (for future comparison)",
        "",
        f"- ori_accuracy: **{f(acc.get('ori_accuracy'))}%**",
        f"- overall_accuracy: **{f(acc.get('overall_accuracy'))}%**",
        f"- S1 duration: **{f(sp.get('S1', {}).get('Benchmark duration (s)'))} s**",
        f"- S8 duration: **{f(sp.get('S8', {}).get('Benchmark duration (s)'))} s**",
        f"- Smax duration: **{f(sp.get('Smax', {}).get('Benchmark duration (s)'))} s**",
        f"- weighted baseline (0.4/0.3/0.3): **{f(phase0, 3)} s**",
        "",
        "## Retry Handling",
        "",
        f"- {retry_note or 'No retry note detected.'}",
        "",
        "## Key Throughput",
        "",
        f"- S1 input tok/s: {f(sp.get('S1', {}).get('Input token throughput (tok/s)'))}",
        f"- S8 input tok/s: {f(sp.get('S8', {}).get('Input token throughput (tok/s)'))}",
        f"- Smax input tok/s: {f(sp.get('Smax', {}).get('Input token throughput (tok/s)'))}",
        "",
        "## VRAM Snapshot",
        "",
        f"- baseline_vram.txt used/free MiB: {f(vr.get('baseline', {}).get('used_mib'))}/{f(vr.get('baseline', {}).get('free_mib'))}",
        f"- baseline_vram_retry.txt used/free MiB: {f(vr.get('retry', {}).get('used_mib'))}/{f(vr.get('retry', {}).get('free_mib'))}",
        "",
        "## Files",
        "",
        "- results/baseline_correctness.txt",
        "- results/baseline_speed.txt",
        "- results/baseline_speed_retry.txt",
        "- outputs/" + run_id + "/summary.json",
    ]

    return "\n".join(lines) + "\n"


def upsert_tracking_csv(path: Path, row: dict[str, Any]) -> None:
    columns = [
        "run_id",
        "run_label",
        "config",
        "ori_accuracy",
        "overall_accuracy",
        "s1_s",
        "s8_s",
        "smax_s",
        "weighted_s",
        "total_duration_s",
        "total_output_tokens",
        "tps_output",
        "note",
        "created_at_utc",
    ]

    existing: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing = list(reader)

    run_id = str(row["run_id"])
    replaced = False
    for i, r in enumerate(existing):
        if r.get("run_id") == run_id and r.get("run_label") == row["run_label"]:
            existing[i] = {k: str(row.get(k, "")) for k in columns}
            replaced = True
            break

    if not replaced:
        existing.append({k: str(row.get(k, "")) for k in columns})

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(existing)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Phase 0 artifacts into report-friendly outputs.")
    parser.add_argument("--results-dir", default="/workspace/sglang/results")
    parser.add_argument("--outputs-dir", default="/workspace/sglang/outputs")
    parser.add_argument("--run-id", required=True, help="Run folder name under outputs/, e.g. 20260301_074356")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_run_dir = Path(args.outputs_dir) / args.run_id

    correctness_text = read_text(results_dir / "baseline_correctness.txt")
    data_profile_text = read_text(results_dir / "baseline_data_profile.txt")
    model_config_text = read_text(results_dir / "baseline_model_config.txt")
    speed_text = read_text(results_dir / "baseline_speed.txt")
    speed_retry_text = read_text(results_dir / "baseline_speed_retry.txt")
    vram_text = read_text(results_dir / "baseline_vram.txt")
    vram_retry_text = read_text(results_dir / "baseline_vram_retry.txt")
    summary_json_text = read_text(output_run_dir / "summary.json")

    summary_obj: dict[str, Any] = {}
    if summary_json_text.strip():
        try:
            summary_obj = json.loads(summary_json_text)
        except json.JSONDecodeError:
            summary_obj = {}

    speed_primary = parse_speed_file(speed_text)
    speed_retry = parse_speed_file(speed_retry_text)

    # Prefer retry speed if it has a valid Smax duration
    use_retry = False
    smax_retry = speed_retry.get("Smax", {}).get("Benchmark duration (s)")
    if isinstance(smax_retry, (int, float)) and smax_retry > 0:
        use_retry = True

    speed = speed_retry if use_retry else speed_primary

    s1 = speed.get("S1", {}).get("Benchmark duration (s)")
    s8 = speed.get("S8", {}).get("Benchmark duration (s)")
    smax = speed.get("Smax", {}).get("Benchmark duration (s)")

    phase0_weighted = weighted_score(
        float(s1) if isinstance(s1, (int, float)) else None,
        float(s8) if isinstance(s8, (int, float)) else None,
        float(smax) if isinstance(smax, (int, float)) else None,
    )

    retry_note = ""
    smax_primary = speed_primary.get("Smax", {}).get("Benchmark duration (s)")
    if isinstance(smax_primary, (int, float)) and smax_primary == 0 and use_retry:
        retry_note = "Initial baseline_speed Smax failed/crashed (0s). baseline_speed_retry is used as canonical baseline."
    elif use_retry:
        retry_note = "Retry metrics are used as canonical baseline."
    else:
        retry_note = "Primary baseline_speed metrics are used."

    accuracy = {
        "ori_accuracy": summary_obj.get("ori_accuracy")
        if summary_obj.get("ori_accuracy") is not None
        else parse_float(correctness_text, r"Average Score:\s*([0-9.]+)%"),
        "overall_accuracy": summary_obj.get("overall_accuracy"),
        "eval_duration_s": summary_obj.get("duration")
        if summary_obj.get("duration") is not None
        else parse_float(correctness_text, r"Total Duration:\s*([0-9.]+)\s*s"),
        "total_output_tokens": summary_obj.get("total_tokens")
        if summary_obj.get("total_tokens") is not None
        else parse_int(correctness_text, r"Total Tokens:\s*In=\d+,\s*Out=(\d+)"),
        "overall_tps_output": parse_float(correctness_text, r"Overall TPS \(Output\):\s*([0-9.]+)\s*tokens/s"),
    }

    report = {
        "run_id": args.run_id,
        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            "correctness": str(results_dir / "baseline_correctness.txt"),
            "speed_primary": str(results_dir / "baseline_speed.txt"),
            "speed_retry": str(results_dir / "baseline_speed_retry.txt"),
            "data_profile": str(results_dir / "baseline_data_profile.txt"),
            "model_config": str(results_dir / "baseline_model_config.txt"),
            "summary_json": str(output_run_dir / "summary.json"),
        },
        "retry_note": retry_note,
        "accuracy": accuracy,
        "data_profile": parse_data_profile(data_profile_text),
        "lightning_layers": extract_lightning_layers(model_config_text),
        "speed": speed,
        "phase0_score": phase0_weighted,
        "vram": {
            "baseline": parse_vram_snapshot(vram_text).__dict__,
            "retry": parse_vram_snapshot(vram_retry_text).__dict__,
        },
    }

    json_out = results_dir / f"phase0_compiled_{args.run_id}.json"
    md_out = results_dir / f"phase0_compiled_{args.run_id}.md"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(build_markdown(report), encoding="utf-8")

    tracking_row = {
        "run_id": args.run_id,
        "run_label": "Baseline",
        "config": "Unmodified",
        "ori_accuracy": accuracy.get("ori_accuracy", ""),
        "overall_accuracy": accuracy.get("overall_accuracy", ""),
        "s1_s": s1 if s1 is not None else "",
        "s8_s": s8 if s8 is not None else "",
        "smax_s": smax if smax is not None else "",
        "weighted_s": f"{phase0_weighted:.3f}" if phase0_weighted is not None else "",
        "total_duration_s": accuracy.get("eval_duration_s", ""),
        "total_output_tokens": accuracy.get("total_output_tokens", ""),
        "tps_output": accuracy.get("overall_tps_output", ""),
        "note": retry_note,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    upsert_tracking_csv(results_dir / "submission_tracking.csv", tracking_row)

    print(f"Wrote {json_out}")
    print(f"Wrote {md_out}")
    print(f"Updated {results_dir / 'submission_tracking.csv'}")


if __name__ == "__main__":
    main()
