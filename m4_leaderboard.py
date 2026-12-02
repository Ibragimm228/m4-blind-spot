import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

from m4_experiment import digest, json_bytes
from screen import M4_ROOT


WORKBOOK_URL = M4_ROOT + "Evaluation%20and%20Ranks.xlsx"
WORKBOOK_SHA256 = "9da8ca21011d747daa1de43d4157ed19ad85a089de9ba3a7da39ead78a49d51e"
SHEET = "Point Forecasts-Frequency"
BASELINES = {"SNaive": "sNaive", "Naive2": "Naive2", "Theta": "Theta", "Comb": "Com"}


def read_rank_table(raw):
    workbook = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    try:
        rows = iter(workbook[SHEET].values)
        panels, frequencies = next(rows), next(rows)
        columns = {}
        panel = None
        for i, (heading, frequency) in enumerate(zip(panels, frequencies)):
            panel = heading or panel
            if frequency == "Monthly":
                columns[panel.lower()] = i
        if set(columns) != {"smape", "mase", "owa"}:
            raise ValueError("Missing Monthly sMAPE, MASE or OWA column")
        methods = {}
        for row in rows:
            if row[0] is not None and all(isinstance(row[i], (int, float)) for i in columns.values()):
                methods[row[0]] = {metric: row[i] for metric, i in columns.items()}
        names = {
            row[0]: row[1] for row in workbook["Point Forecasts-Summary"].values
            if type(row[0]) is int
        }
        return methods, names
    finally:
        workbook.close()


def workbook_owa(values, reference):
    return (round(values["smape"], 3) / reference["smape"]
            + round(values["mase"], 3) / reference["mase"]) / 2


def hypothetical_rank(owa, submissions):
    return 1 + sum(other < owa - 1e-12 for other in submissions)


def compare(results, methods, names):
    submissions = sorted((metrics["owa"], name) for name, metrics in methods.items() if type(name) is int)
    reference = methods["Naive2"]
    comparison = {}
    for key, posted_name in BASELINES.items():
        official = methods[posted_name]
        entry = results["models"][key]
        recalc = workbook_owa(entry["baseline"], reference)
        equivalent = (
            all(round(entry["baseline"][m], 3) == official[m] for m in ("smape", "mase"))
            and abs(recalc - official["owa"]) < 1e-12
        )
        positions = {}
        for variant in ("baseline", "corrected"):
            comparable_owa = workbook_owa(entry[variant], reference)
            positions[variant] = {
                "owa_workbook_precision": comparable_owa,
                "hypothetical_rank": hypothetical_rank(comparable_owa, [v for v, _ in submissions]),
            }
        comparison[key] = {
            "published": official,
            "published_name": posted_name,
            "reproduced_at_workbook_precision": equivalent,
            "unrounded_baseline_owa_minus_workbook": entry["baseline"]["owa"] - official["owa"],
            "positions": positions,
        }
    return {
        "workbook": WORKBOOK_URL, "workbook_sha256": WORKBOOK_SHA256, "sheet": SHEET,
        "submission_count": len(submissions), "frequency": "Monthly",
        "top_3": [
            {"id": method_id, "name": names[method_id], "owa": owa}
            for owa, method_id in submissions[:3]
        ],
        "models": comparison,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare frozen M4 results with the official Monthly table")
    parser.add_argument("--test-results", type=Path, default=Path("results/m4-test.json"))
    parser.add_argument("--workbook", type=Path, help="Use a local copy of the official workbook")
    parser.add_argument("--output", type=Path, default=Path("results/m4-leaderboard.json"))
    args = parser.parse_args()
    if args.workbook:
        raw = args.workbook.read_bytes()
    else:
        with urlopen(WORKBOOK_URL, timeout=60) as source:
            raw = source.read()
    if digest(raw) != WORKBOOK_SHA256:
        raise ValueError("Official workbook checksum mismatch")
    methods, names = read_rank_table(raw)
    report = compare(json.loads(args.test_results.read_text()), methods, names)
    if report["submission_count"] != 49:
        raise ValueError("Expected 49 original scored point forecast submissions")
    args.output.write_bytes(json_bytes(report))
    for key, model in report["models"].items():
        start, end = (model["positions"][k]["hypothetical_rank"] for k in ("baseline", "corrected"))
        print(f"{key}: workbook match={model['reproduced_at_workbook_precision']}; "
              f"hypothetical Monthly rank {start} -> {end} / 50")


if __name__ == "__main__":
    main()
