"""Draw docs/img/ntrex.png from benchmarks/ntrex.tsv: chrF of IndicTrans2 and the other model.

Run from the repo root: python docs/img/plot_ntrex.py
The plot data goes to docs/img/ntrex.json first. With DOCS_FIGURES_DATA_ONLY set,
only that file is written, and matplotlib is not needed.
"""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IT2, OTHER, TEXT, GRID = "#257de0", "#f47230", "#191919", "#e6e6e6"


def main():
    with open(ROOT / "benchmarks" / "ntrex.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    it2 = {(r["src"], r["tgt"]): float(r["chrF"]) for r in rows if r["route"].startswith("indictrans2-")}
    pairs = []
    for r in rows:
        key = (r["src"], r["tgt"])
        if key in it2 and not r["route"].startswith("indictrans2-"):
            other = "opus-mt" if r["route"].startswith("opus-mt-") else "m2m100-418M"
            pairs.append({"pair": f"{key[0]} -> {key[1]}", "other_model": other,
                          "other_chrF": float(r["chrF"]), "indictrans2_chrF": it2[key]})
    pairs.sort(key=lambda p: p["indictrans2_chrF"] - p["other_chrF"], reverse=True)
    (ROOT / "docs" / "img" / "ntrex.json").write_text(
        json.dumps({"pairs": pairs}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if os.environ.get("DOCS_FIGURES_DATA_ONLY"):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 0.42 * len(pairs) + 1.2), facecolor="white")
    ax.set_facecolor("white")
    h = 0.38
    for i, p in enumerate(pairs):
        for off, v, colour, label in ((-h / 2, p["indictrans2_chrF"], IT2, "IndicTrans2 dist-200M"),
                                      (h / 2, p["other_chrF"], OTHER, "other model")):
            ax.barh(i + off, v, height=h, color=colour, label=label if i == 0 else None)
            ax.text(v, i + off, f" {v:.1f}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(pairs)), [f'{p["pair"]}  ({p["other_model"]})' for p in pairs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("chrF, first 100 rows of NTREX-128", fontsize=8)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "ntrex.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
