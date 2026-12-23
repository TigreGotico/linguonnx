"""Draw docs/img/speed.png from benchmarks/speed.json: median ms per sentence.

Run from the repo root: python docs/img/plot_speed.py
The plot data goes to docs/img/speed.json first. With DOCS_FIGURES_DATA_ONLY set,
only that file is written, and matplotlib is not needed.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GREEDY, BEAM4, ARGOS, TEXT, GRID = "#257de0", "#f47230", "#191919", "#191919", "#e6e6e6"


def main():
    data = json.loads((ROOT / "benchmarks" / "speed.json").read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if r["package"] == "linguonnx"]
    argos = {r["tgt"]: r["median_ms"] for r in data["rows"] if r["package"] == "argos-translate"}
    groups = list(dict.fromkeys((r["tgt"], r["precision"]) for r in rows))
    median = {f'{r["tgt"]} {r["precision"]} {r["num_beams"]}': r["median_ms"] for r in rows}
    plot = {"cpu": data["cpu"], "threads": data["threads"], "groups": groups,
            "median_ms": median, "argos_median_ms": argos}
    (ROOT / "docs" / "img" / "speed.json").write_text(
        json.dumps(plot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if os.environ.get("DOCS_FIGURES_DATA_ONLY"):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 0.42 * len(groups) + 1.2), facecolor="white")
    ax.set_facecolor("white")
    h = 0.38
    for i, (tgt, precision) in enumerate(groups):
        for off, beams, colour in ((-h / 2, 1, GREEDY), (h / 2, 4, BEAM4)):
            v = median[f"{tgt} {precision} {beams}"]
            ax.barh(i + off, v, height=h, color=colour,
                    label=f"num_beams={beams}" if i == 0 else None)
            ax.text(v, i + off, f" {v:.0f}", va="center", fontsize=7, color=TEXT)
        if tgt in argos:
            ax.plot(argos[tgt], i, marker="D", color=ARGOS, markersize=4,
                    label="argos-translate" if i == 0 else None)
    ax.set_yticks(range(len(groups)), [f"en→{t}  {p}" for t, p in groups], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"median ms per sentence, {data['threads']} thread, {data['cpu']}", fontsize=8)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "img" / "speed.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
