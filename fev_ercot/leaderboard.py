import argparse
import csv
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

import yaml

from m4_experiment import digest, json_bytes


REVISION = "29b66612f057697a5bfc1d36966f269ba1a1f258"
ARCHIVE = f"https://codeload.github.com/autogluon/fev/tar.gz/{REVISION}"
FINGERPRINT = "60f5c61c335ca94b"
SQL_TIE_TOLERANCE = 1e-6
TASK = {
    "dataset_config": "ercot_1D", "horizon": "28", "initial_cutoff": "-560",
    "window_step_size": "28", "num_windows": "20", "seasonality": "7", "eval_metric": "SQL",
}


def read_task_table(raw):
    published = {}
    count = 0
    task_dir = f"fev-{REVISION}/benchmarks/fev_bench/"
    prefix = task_dir + "results/"
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        with archive.extractfile(task_dir + "models.yaml") as source:
            registration = yaml.safe_load(source)
        for file in archive:
            if not (file.name.startswith(prefix) and file.name.endswith(".csv") and file.isfile()):
                continue
            with io.TextIOWrapper(archive.extractfile(file), encoding="utf-8-sig") as reader:
                for row in csv.DictReader(reader):
                    if row.get("dataset_config") != TASK["dataset_config"]:
                        continue
                    count += 1
                    if not all(row.get(k) == value for k, value in TASK.items()):
                        continue
                    name = row["model_name"]
                    if name in published:
                        raise ValueError(f"Duplicate published result: {name}")
                    metadata = registration.get(Path(file.name).stem, {})
                    published[name] = {
                        m: float(row[m]) for m in ("SQL", "MASE", "WQL") if row.get(m)
                    } | {
                        "fingerprint": row["dataset_fingerprint"], "file": Path(file.name).name,
                        "leaderboard_visible": bool(metadata and not metadata.get("hidden", False)),
                    }
    return published, count


def compare(test, published, raw_count):
    exact = {n: m for n, m in published.items() if m["fingerprint"] == FINGERPRINT}
    visible = {n: m for n, m in published.items() if m["leaderboard_visible"]}
    comparison = {}
    for name, row in test["models"].items():
        official = exact[name]
        differences = {m: row["baseline"][m] - official[m] for m in ("SQL", "MASE", "WQL")}
        ranks = {}
        for variant in ("baseline", "corrected"):
            sql = row[variant]["SQL"]
            ranks[variant] = {
                "same_fingerprint": 1 + sum(r["SQL"] < sql - SQL_TIE_TOLERANCE for r in exact.values()),
                "same_task_settings": 1 + sum(r["SQL"] < sql - SQL_TIE_TOLERANCE for r in published.values()),
                "visible_same_task_settings": 1 + sum(
                    r["SQL"] < sql - SQL_TIE_TOLERANCE for r in visible.values()
                ),
            }
        comparison[name] = {
            "published": official, "baseline_minus_published": differences,
            "baseline_match_1e-5": all(abs(d) < 1e-5 for d in differences.values()),
            "hypothetical_sql_ranks": ranks,
        }
    return {
        "source": ARCHIVE, "fingerprint": FINGERPRINT, "settings": TASK,
        "rank_tie_tolerance_sql": SQL_TIE_TOLERANCE,
        "data_rows": raw_count, "same_task_settings": len(published), "same_fingerprint": len(exact),
        "visible_same_task_settings": len(visible),
        "best_same_fingerprint": min(exact, key=lambda k: exact[k]["SQL"]),
        "best_same_task_settings": min(published, key=lambda k: published[k]["SQL"]),
        "best_visible_same_task_settings": min(visible, key=lambda k: visible[k]["SQL"]),
        "published": published, "models": comparison,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare ERCOT 1D SQL with a pinned fev-bench snapshot")
    parser.add_argument("--archive", type=Path, help="Local copy of the pinned fev source tarball")
    parser.add_argument("--test", type=Path, default=Path("fev_ercot/results/test.json"))
    parser.add_argument("--output", type=Path, default=Path("fev_ercot/results/leaderboard.json"))
    args = parser.parse_args()
    if args.archive:
        raw = args.archive.read_bytes()
    else:
        with urlopen(ARCHIVE, timeout=60) as response:
            raw = response.read()
    published, count = read_task_table(raw)
    report = compare(json.loads(args.test.read_text()), published, count)
    report["archive_sha256"] = digest(raw)
    args.output.write_bytes(json_bytes(report))
    print(f"ERCOT 1D: {report['same_task_settings']}/{count} rows match task settings; "
          f"{report['visible_same_task_settings']} visible; "
          f"{report['same_fingerprint']} match the benchmark fingerprint")
    for name, row in report["models"].items():
        ranks = row["hypothetical_sql_ranks"]
        print(f"{name}: reference match={row['baseline_match_1e-5']}; rank {ranks['baseline']} -> {ranks['corrected']}")


if __name__ == "__main__":
    main()
