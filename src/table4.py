"""Table 4: gzip vs the average of all Table 3 baselines (excluding TextLength).

Recomputes the paper's averages from its Table 3 rows (results/paper_values.json), checks them
against the printed Table 4, and adds our gzip accuracies under the authors' scoring and with
fair tie-breaking. Writes results/table4.md.

Usage: python -I src/table4.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Table 3 column -> our result directory
RESULT_DIR = {"ag_news": "ag_news", "dbpedia": "dbpedia_test1000_seed0", "yahoo": "yahoo_test1000_seed0",
              "20news": "20news", "ohsumed": "ohsumed", "R8": "R8", "R52": "R52"}


def main():
    p = json.loads((ROOT / "results" / "paper_values.json").read_text())
    cols, rows = p["table3_baselines"]["columns"], p["table3_baselines"]["rows"]
    lines = ["| Dataset | Average (paper Table 4) | Average (recomputed) | gzip (paper) | gzip (ours) | "
             "gzip, fair tie-break (ours) | Paper: gzip ≥ average? | Ours fair: gzip ≥ average? |",
             "|---|---|---|---|---|---|---|---|"]
    for j, col in enumerate(cols):
        avg = np.mean([v[j] for name, v in rows.items() if name != "TextLength"])
        scores = json.loads((ROOT / "results" / RESULT_DIR[col] / "scores.json").read_text())["full"]
        ours, fair = scores["original"]["acc"], scores["fair_random"]["acc"]
        paper_avg = p["table4"]["average"][col]
        paper_gzip = p["gzip_full"][RESULT_DIR[col]]
        lines.append(f"| {col} | {paper_avg:.3f} | {avg:.3f} | {paper_gzip:.3f} | {ours:.3f} | {fair:.3f} | "
                     f"{'yes' if paper_gzip >= paper_avg else 'no'} | {'yes' if fair >= paper_avg else 'no'} |")
    out = "\n".join(lines) + "\n"
    (ROOT / "results" / "table4.md").write_text(
        "# Table 4: gzip vs the average of the Table 3 baselines (excluding TextLength)\n\n"
        "Baseline numbers are the paper's own (cited, not rerun). DBpedia and YahooAnswers: our gzip on\n"
        "1,000-item test samples (Yahoo: seed-0 sample; both samples combined give 0.603 / fair 0.455).\n\n"
        + out + "\nFinding: the recomputed average of the 12 baselines does not match the printed Table 4 on\n"
        "20News, Ohsumed, R8 and R52. An exhaustive search over subsets of the 12 baselines finds exactly one\n"
        "subset matching all 7 printed values to ±0.001: all baselines except VDCNN (and TextLength). The caption\n"
        "only mentions excluding TextLength. Dropping VDCNN raises the average, so it does not favour gzip.\n"
        "With fair tie-breaking, gzip is below the average on all 7 datasets (paper: above on 5 of 7).\n")
    print(out)


if __name__ == "__main__":
    main()
