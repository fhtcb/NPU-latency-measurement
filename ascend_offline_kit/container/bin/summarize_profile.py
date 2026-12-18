#!/usr/bin/env python3
"""Summarize Ascend profiler CSV output without pandas.

Typical inputs (after analyze_profiles.py) are kernel_details.csv and
op_statistic.csv under ASCEND_PROFILER_OUTPUT.  The script keeps statistics
per source file and per kernel name / input-shape pair.  It never sums across
separate device files, because durations from different ranks/devices are not
automatically additive or exchangeable.

Important limits:
  * This is device-kernel timing, not a complete logical-operator cost.
  * A service profile made from a normal request contains prefill as well as
    decode.  Do not label such a summary "decode only".
  * The latency contract in the E2 task requires explicit shapes, warmup,
    repeated timings, cache state and split labels; those are not inferred here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


NAME_COLUMNS = ("name", "optype", "operatorname", "opname", "kernelname", "type")
DURATION_COLUMNS = ("durationus", "taskdurationus", "duration", "taskduration")
STAT_TOTAL_COLUMNS = ("totaltimeus", "totaltime", "totaltimeus")
STAT_AVG_COLUMNS = ("avgtimeus", "avgtime", "averagetimeus", "meanus")
STAT_COUNT_COLUMNS = ("count", "calls", "callcount")
SHAPE_COLUMNS = ("inputshapes", "inputshape")


def norm(column: str) -> str:
    value = column.strip().lower().replace("μ", "u").replace("µ", "u")
    return re.sub(r"[^a-z0-9]+", "", value)


def pick_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    by_norm = {norm(field): field for field in fieldnames if field}
    for candidate in candidates:
        if candidate in by_norm:
            return by_norm[candidate]
    return None


def number(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def stats(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "event_count": len(ordered),
        "sum_us": round(sum(ordered), 3),
        "mean_us": round(sum(ordered) / len(ordered), 3) if ordered else 0.0,
        "median_us": round(percentile(ordered, 0.5), 3),
        "p90_us": round(percentile(ordered, 0.9), 3),
        "p99_us": round(percentile(ordered, 0.99), 3),
        "min_us": round(ordered[0], 3) if ordered else 0.0,
        "max_us": round(ordered[-1], 3) if ordered else 0.0,
    }


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [field for field in (reader.fieldnames or []) if field is not None]
        rows = list(reader)
    return fieldnames, rows


def parse_event_file(path: Path, label: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    fieldnames, rows = read_csv_rows(path)
    if not fieldnames:
        return [], [], [f"{label}: empty CSV or missing header"]
    name_column = pick_column(fieldnames, NAME_COLUMNS)
    duration_column = pick_column(fieldnames, DURATION_COLUMNS)
    shape_column = pick_column(fieldnames, SHAPE_COLUMNS)
    if name_column is None or duration_column is None:
        return [], [], [
            f"{label}: could not identify name/duration columns; header={fieldnames[:12]}"
        ]

    name_values: dict[str, list[float]] = defaultdict(list)
    shape_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    skipped = 0
    for row in rows:
        duration = number(row.get(duration_column))
        if duration is None:
            skipped += 1
            continue
        name = (row.get(name_column) or "<empty>").strip()
        shape = (row.get(shape_column) or "") if shape_column else ""
        name_values[name].append(duration)
        shape_values[(name, shape)].append(duration)

    if skipped:
        errors.append(f"{label}: skipped {skipped} row(s) with a missing/non-numeric duration")
    by_name: list[dict[str, Any]] = []
    for name, values in name_values.items():
        item = {"source": label, "name": name, **stats(values), "shape_variants": len({s for n, s in shape_values if n == name})}
        by_name.append(item)
    by_name.sort(key=lambda item: float(item["sum_us"]), reverse=True)

    by_shape: list[dict[str, Any]] = []
    for (name, shape), values in shape_values.items():
        item = {"source": label, "name": name, "input_shapes": shape, **stats(values)}
        by_shape.append(item)
    by_shape.sort(key=lambda item: float(item["sum_us"]), reverse=True)
    return by_name, by_shape, errors


def parse_statistic_file(path: Path, label: str) -> tuple[list[dict[str, Any]], list[str]]:
    fieldnames, rows = read_csv_rows(path)
    if not fieldnames:
        return [], [f"{label}: empty CSV or missing header"]
    name_column = pick_column(fieldnames, ("optype", "opname", "name", "operatorname", "type"))
    total_column = pick_column(fieldnames, STAT_TOTAL_COLUMNS)
    avg_column = pick_column(fieldnames, STAT_AVG_COLUMNS)
    count_column = pick_column(fieldnames, STAT_COUNT_COLUMNS)
    if name_column is None or (total_column is None and avg_column is None):
        return [], [f"{label}: unrecognized op_statistic columns; header={fieldnames[:12]}"]

    out: list[dict[str, Any]] = []
    for row in rows:
        count = number(row.get(count_column)) if count_column else None
        total = number(row.get(total_column)) if total_column else None
        average = number(row.get(avg_column)) if avg_column else None
        if total is None and average is not None and count is not None:
            total = average * count
        out.append(
            {
                "source": label,
                "op_type": (row.get(name_column) or "").strip(),
                "count": int(count) if count is not None else None,
                "total_us": round(total, 3) if total is not None else None,
                "avg_us": round(average, 3) if average is not None else None,
            }
        )
    out.sort(key=lambda item: (item["total_us"] is None, -(item["total_us"] or 0.0)))
    return out, []


def markdown_cell(value: Any, limit: int = 160) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Profile output directory or one CSV file")
    parser.add_argument("--output", type=Path, required=True, help="Directory for summary files")
    parser.add_argument("--top", type=int, default=30, help="Rows shown in Markdown tables")
    args = parser.parse_args()

    root = args.input
    if not root.exists():
        print(f"ERROR: input does not exist: {root}", file=sys.stderr)
        return 2

    if root.is_dir():
        csv_files = sorted(path for path in root.rglob("*.csv") if path.is_file())
    else:
        csv_files = [root]

    kernel_files = [p for p in csv_files if "kernel_details" in p.name.lower()]
    if not kernel_files:
        kernel_files = [p for p in csv_files if "op_summary" in p.name.lower()]
    stat_files = [p for p in csv_files if "op_statistic" in p.name.lower()]

    all_by_name: list[dict[str, Any]] = []
    all_by_shape: list[dict[str, Any]] = []
    all_stats: list[dict[str, Any]] = []
    errors: list[str] = []

    def label_for(path: Path) -> str:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return path.name

    for path in kernel_files:
        label = label_for(path)
        by_name, by_shape, file_errors = parse_event_file(path, label)
        errors.extend(file_errors)
        if not by_name and not file_errors:
            errors.append(f"{label}: no numeric rows")
        all_by_name.extend(by_name)
        all_by_shape.extend(by_shape)

    for path in stat_files:
        label = label_for(path)
        rows, file_errors = parse_statistic_file(path, label)
        errors.extend(file_errors)
        all_stats.extend(rows)

    if not all_by_name and not all_stats:
        print("ERROR: no recognized kernel/op timing rows found.", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "kernel_summary_by_name.csv",
        all_by_name,
        ["source", "name", "event_count", "sum_us", "mean_us", "median_us", "p90_us", "p99_us", "min_us", "max_us", "shape_variants"],
    )
    write_csv(
        args.output / "kernel_summary_by_name_shape.csv",
        all_by_shape,
        ["source", "name", "input_shapes", "event_count", "sum_us", "mean_us", "median_us", "p90_us", "p99_us", "min_us", "max_us"],
    )
    write_csv(
        args.output / "op_statistic_rows.csv",
        all_stats,
        ["source", "op_type", "count", "total_us", "avg_us"],
    )

    lines: list[str] = []
    lines.append("# Ascend profile summary")
    lines.append("")
    lines.append(f"- Input: `{root}`")
    lines.append(f"- Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Kernel event files: {len(kernel_files)}; op_statistic files: {len(stat_files)}")
    lines.append("")
    lines.append("> Timing is Ascend device-kernel time (`Duration(us)` or fallback `op_summary`). It is not a")
    lines.append("> complete logical-operator cost. A profile of a normal request mixes prefill and decode;")
    lines.append("> do not treat this table as a decode-only calibration result. Values are grouped by source")
    lines.append("> file and are not summed across devices/ranks.")
    lines.append("")
    if len(kernel_files) > 1:
        lines.append(f"> WARNING: {len(kernel_files)} kernel event files were found. Tables below are per file; do not")
        lines.append("> add ranks or devices together without an explicit aggregation contract.")
        lines.append("")

    lines.append("## Top kernels by summed duration")
    lines.append("")
    shown_sources = 0
    for source in sorted({row["source"] for row in all_by_name}):
        rows = [row for row in all_by_name if row["source"] == source]
        if not rows:
            continue
        shown_sources += 1
        lines.append(f"### `{source}`")
        lines.append("")
        lines.append("| kernel name | count | sum us | mean us | median us | p90 us | max us |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in rows[: args.top]:
            lines.append(
                f"| {markdown_cell(row['name'])} | {row['event_count']} | {fmt(row['sum_us'])} | "
                f"{fmt(row['mean_us'])} | {fmt(row['median_us'])} | {fmt(row['p90_us'])} | {fmt(row['max_us'])} |"
            )
        lines.append("")
        lines.append("### Top kernel + input-shape pairs")
        lines.append("")
        lines.append("| kernel name | input shapes | count | mean us | p90 us |")
        lines.append("|---|---|---:|---:|---:|")
        shape_rows = [row for row in all_by_shape if row["source"] == source]
        for row in shape_rows[: args.top]:
            lines.append(
                f"| {markdown_cell(row['name'])} | {markdown_cell(row['input_shapes'])} | "
                f"{row['event_count']} | {fmt(row['mean_us'])} | {fmt(row['p90_us'])} |"
            )
        lines.append("")
    if shown_sources == 0:
        lines.append("No kernel event rows were found.")
        lines.append("")

    if all_stats:
        lines.append("## op_statistic (aggregated by profiler; separate from kernel tables)")
        lines.append("")
        for source in sorted({row["source"] for row in all_stats}):
            rows = [row for row in all_stats if row["source"] == source]
            lines.append(f"### `{source}`")
            lines.append("")
            lines.append("| op type | count | total us | avg us |")
            lines.append("|---|---:|---:|---:|")
            for row in rows[: args.top]:
                lines.append(
                    f"| {markdown_cell(row['op_type'])} | {fmt(row['count'])} | "
                    f"{fmt(row['total_us'])} | {fmt(row['avg_us'])} |"
                )
            lines.append("")

    if errors:
        lines.append("## Parser warnings")
        lines.append("")
        for error in errors:
            lines.append(f"- {markdown_cell(error, limit=1000)}")
        lines.append("")

    (args.output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "input": str(root),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "event_files": [label_for(path) for path in kernel_files],
        "statistic_files": [label_for(path) for path in stat_files],
        "by_name": all_by_name,
        "by_name_shape": all_by_shape,
        "op_statistic": all_stats,
        "errors": errors,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Summary written to {args.output / 'summary.md'}")
    print(f"CSV: {args.output / 'kernel_summary_by_name.csv'}")
    print(f"CSV: {args.output / 'kernel_summary_by_name_shape.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
