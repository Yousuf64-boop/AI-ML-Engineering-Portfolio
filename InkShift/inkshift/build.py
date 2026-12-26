"""Write an entirely offline report and a compact benchmark table."""

import csv
import json
from pathlib import Path

from .experiment import OFFSETS, fit, remap, selective_metrics, translate


def build():
    base = Path(__file__).parent
    dest = base.parent / "docs"
    dest.mkdir(exist_ok=True)
    lab = fit()
    report = lab.report()
    html = (base / "template.html").read_text(encoding="utf-8")
    data = json.dumps(report, allow_nan=False, separators=(",", ":"))
    assert html.count("__REPORT__") == 1
    (dest / "index.html").write_text(html.replace("__REPORT__", data), encoding="utf-8")
    rows = []
    for offset, run in zip(OFFSETS, report["runs"], strict=True):
        p = lab.classifier.predict_proba(translate(lab.test, offset))
        for swap in (False, True):
            truth = remap(lab.truth) if swap else lab.truth
            results = selective_metrics(p, truth, lab.cutoff, 0.9)
            rows.append({"offset": offset, "swapped": swap, "auc": run["auc"], **results})
    with (dest / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    build()
