import csv
import json
from pathlib import Path


def save_evaluation_report(report, output_dir="outputs/evaluation"):
    """Write a machine-readable summary and one row per evaluation seed."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = Path(report["checkpoint"]).stem
    stem = f"{checkpoint_name}_multiseed"
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = report.get("per_seed", [])
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    return str(json_path), str(csv_path)
