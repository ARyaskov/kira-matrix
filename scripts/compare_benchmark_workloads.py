"""Compare CLI benchmark reports from matching hosts, fixtures and commands."""

import argparse
import json
import math
from pathlib import Path


CONFIG_KEYS = (
    "schema", "host_profile", "build_profile", "scratch_sample_seconds",
    "comparison_versions", "operation", "right_columns", "external_sort_run_entries",
    "repetitions", "warmups",
)
METRICS = (
    "median_wall_seconds", "mad_wall_seconds", "median_peak_rss_bytes",
    "max_sampled_scratch_bytes", "stored_entries_per_second", "max_absolute_error",
)


def measurements(report):
    results = {}
    for dataset in report["datasets"]:
        fixture = dataset["matrix_sha256"]
        for reading in dataset["measurements"]:
            key = (fixture, reading["implementation"], reading["requested_threads"])
            if key in results:
                raise ValueError(f"repeated benchmark measurement {key}")
            if any(not math.isfinite(reading[name]) or reading[name] < 0 for name in METRICS):
                raise ValueError(f"invalid benchmark measurements {key}")
            results[key] = (dataset["input"], reading)
    if not results:
        raise ValueError("benchmark report contains no measurements")
    return results


def compare_reports(current, baseline, relative_limit):
    if current["schema"] != 2 or any(current[key] != baseline.get(key) for key in CONFIG_KEYS):
        return None
    current_rows = measurements(current)
    baseline_rows = measurements(baseline)
    if current_rows.keys() != baseline_rows.keys():
        return None
    rows = []
    for key, (dataset, actual) in current_rows.items():
        _, previous = baseline_rows[key]
        flags = []
        for metric, tolerance_floor, noise in (
            ("median_wall_seconds", 0.0, 3 * max(actual["mad_wall_seconds"], previous["mad_wall_seconds"])),
            ("median_peak_rss_bytes", 4 << 20, 0),
            ("max_sampled_scratch_bytes", 64 << 10, 0),
            ("max_absolute_error", 0, 0),
        ):
            allowed = max(tolerance_floor, noise, previous[metric] * relative_limit)
            if actual[metric] - previous[metric] > allowed:
                flags.append(metric)
        deltas = {}
        for metric in METRICS:
            before = previous[metric]
            after = actual[metric]
            deltas[metric] = {
                "baseline": before,
                "current": after,
                "relative_change": (after - before) / before if before else None,
            }
        rows.append({
            "dataset": dataset, "matrix_sha256": key[0], "implementation": key[1],
            "requested_threads": key[2], "metrics": deltas, "regressions": flags,
        })
    return rows


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--relative-limit", type=float, default=0.20)
    parser.add_argument("--fail-on-regressions", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.relative_limit) or args.relative_limit < 0:
        parser.error("--relative-limit requires a finite nonnegative value")
    past_runs = sorted(
        (path for path in args.baseline_dir.iterdir()
         if path.is_dir() and path.name.isascii() and path.name.isdecimal()),
        key=lambda path: int(path.name),
        reverse=True,
    )
    results = []
    regressions = 0
    for report in args.reports:
        current = load(report)
        measurements(current)
        for run in past_runs:
            previous = run / report.name
            if not previous.is_file():
                continue
            rows = compare_reports(current, load(previous), args.relative_limit)
            if rows is None:
                continue
            count = sum(len(row["regressions"]) for row in rows)
            regressions += count
            results.append({"report": report.name, "baseline_run": int(run.name), "rows": rows})
            print(f"{report.name}: run {run.name}, {len(rows)} comparisons, {count} regressions")
            for row in rows:
                for metric in row["regressions"]:
                    values = row["metrics"][metric]
                    print(f"  {row['dataset']} {row['implementation']} "
                          f"threads={row['requested_threads']} {metric}: "
                          f"{values['baseline']} -> {values['current']}")
            break
        else:
            print(f"{report.name}: no matching run yet")
            results.append({"report": report.name, "baseline_run": None, "rows": []})
    args.output.write_text(json.dumps({"reports": results, "regressions": regressions}, indent=2) + "\n",
                           encoding="utf-8")
    return int(args.fail_on_regressions and regressions > 0)


if __name__ == "__main__":
    raise SystemExit(main())
