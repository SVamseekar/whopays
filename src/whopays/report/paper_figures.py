"""Static figures of the audit paper, drawn from the committed result tables.

Each function takes logged tables and returns a matplotlib figure. Light surface only: the
figures are for print. Colours are a validated colour-blind-safe set; every series also has its
own marker or position, so nothing depends on colour alone.
"""
from __future__ import annotations

import math

import pandas as pd

from whopays.languages import CODES, LANGUAGES

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
# Weight precision is ordered, so it takes steps of one hue, darker for fewer bits.
PRECISION = {"w8_rtn": ("8-bit", "#84b9f3", "o"), "w4_gptq": ("4-bit", BLUE, "s"),
             "w3_gptq": ("3-bit", "#0e3d7e", "D")}
WEIGHTS = {"fp16": "FP16", "w8_rtn": "8-bit", "w4_gptq": "4-bit", "w3_gptq": "3-bit"}
STYLE = {"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": GRID,
         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
         "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
         "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
         "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
         "pdf.fonttype": 42}


def size_name(model: str) -> str:
    return next(part for part in model.split("-") if part.endswith("B") and part[0].isdigit())


def _models(table: pd.DataFrame) -> list[str]:
    return sorted(table.model.unique(), key=lambda m: float(size_name(m)[:-1]))


def _complete(frame: pd.DataFrame, column: str = "lang") -> pd.DataFrame:
    """Rows in the canonical language order; every language must be there exactly once."""
    if sorted(frame[column]) != sorted(CODES):
        raise ValueError("a figure must show every language exactly once")
    return frame.set_index(column).loc[list(CODES)]


def _language_axis(ax) -> None:
    ax.set_yticks(range(len(CODES)), [LANGUAGES[c].name.split(" (")[0] for c in CODES])
    ax.set_ylim(len(CODES) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)


def precision_figure(config: pd.DataFrame):
    """Belebele change per language for each weight precision, full cache, with intervals."""
    import matplotlib.pyplot as plt

    rows = config[(config.task == "belebele") & (config.kv == "full") & (config.seed == 0)
                  & config.calib.isin(["none", "multi"])]
    models = _models(rows)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(models), figsize=(7.2, 3.7), sharex=True, sharey=True,
                                 layout="constrained", squeeze=False)
        for ax, model in zip(axes[0], models, strict=True):
            ax.axvline(0, color=MUTED, linewidth=1)
            for weight, (label, colour, marker) in PRECISION.items():
                cell = _complete(rows[(rows.model == model) & (rows.weight == weight)])
                y = range(len(cell))
                ax.hlines(y, 100 * cell.low, 100 * cell.high, color=colour, linewidth=2)
                ax.plot(100 * cell.delta, y, marker, color=colour, markersize=6.5,
                        markeredgecolor="white", markeredgewidth=1, label=label)
            _language_axis(ax)
            ax.set_title(f"Qwen2.5-{size_name(model)}")
        fig.supxlabel("Change in Belebele accuracy from FP16 (points)", fontsize=9)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncols=3, title=None)
    return fig


def _place_labels(ax, points: list[tuple[float, float, str]]) -> None:
    """Label each point at the nearest free spot, with a leader line when it is not adjacent.

    Works in printer's points on a layout that must not change afterwards.
    """
    scale = ax.figure.dpi / 72
    centres = [ax.transData.transform((x, y)) / scale for x, y, _ in points]
    taken = [(x - 4, y - 4, x + 4, y + 4) for x, y in centres]
    left, bottom, right, top = (v / scale for v in ax.bbox.extents)
    angles = [math.radians(d) for d in range(0, 360, 15)]

    def free(box) -> bool:
        inside = left <= box[0] and box[2] <= right and bottom <= box[1] and box[3] <= top
        return inside and not any(box[0] < t[2] and box[2] > t[0] and box[1] < t[3]
                                  and box[3] > t[1] for t in taken)

    def clearance(x, y, own) -> float:
        return min(math.hypot(x - cx, y - cy) for i, (cx, cy) in enumerate(centres) if i != own)

    # Crowded points choose first, because they have the fewest free spots.
    for i in sorted(range(len(points)), key=lambda i: clearance(*centres[i], i)):
        (px, py), (x, y, text) = centres[i], points[i]
        for radius in (10, 16, 22, 28, 34):
            spots = [(radius * math.cos(t), radius * math.sin(t)) for t in angles]
            spots = [(dx, dy) for dx, dy in spots
                     if free((px + dx - 6, py + dy - 5, px + dx + 6, py + dy + 5))]
            if spots:
                dx, dy = max(spots, key=lambda d: clearance(px + d[0], py + d[1], i))
                break
        else:
            raise ValueError(f"no free spot for label {text}")
        taken.append((px + dx - 6, py + dy - 5, px + dx + 6, py + dy + 5))
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center",
                    va="center", fontsize=8, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6, shrinkA=4,
                                    shrinkB=3) if radius > 10 else None)


def metric_figure(config: pd.DataFrame, fp16: pd.DataFrame, h1: pd.DataFrame,
                  h1_raw: pd.DataFrame, *, weight: str = "w3_gptq", chance: float = 0.25):
    """The same losses in points and as a share of above-chance accuracy, against FP16 accuracy.

    The printed correlations come from the H1 tables, which leave English out.
    """
    import matplotlib.pyplot as plt

    rows = config[(config.task == "belebele") & (config.kv == "full") & (config.seed == 0)
                  & (config.weight == weight) & (config.calib == "multi")]
    models = _models(rows)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(models), 2, figsize=(7.2, 5.4), sharex=True, sharey="col",
                                 layout="constrained", squeeze=False)
        for line, model in zip(axes, models, strict=True):
            cell = _complete(rows[rows.model == model])
            base = _complete(fp16[fp16.model == model]).accuracy
            loss = -cell.delta
            for ax, values, table, name in (
                    (line[0], 100 * loss, h1_raw, "points lost"),
                    (line[1], 100 * loss / (base - chance), h1,
                     "share of above-chance accuracy")):
                stats = table[(table.model == model) & (table.weight == weight)
                              & (table.kv == "full")].iloc[0]
                ax.plot(100 * base, values, "o", color=BLUE, markersize=6.5,
                        markeredgecolor="white", markeredgewidth=1)
                rho, low, high = (f"{stats[f'fp16_accuracy_{k}']:+.2f}".replace("-", "−")
                                  for k in ("rho", "low", "high"))
                ax.set_title(f"{size_name(model)}: {name}\n", fontsize=9.5)
                ax.text(0, 1.02, f"ρ = {rho} [{low}, {high}]", transform=ax.transAxes,
                        color=MUTED, fontsize=8.5)
                ax.margins(0.1, 0.16)
        for ax in axes[-1]:
            ax.set_xlabel("FP16 accuracy (%)")
        for line in axes:
            line[0].set_ylabel("Accuracy loss (points)")
            line[1].set_ylabel("Share lost (%)")
        fig.canvas.draw()  # solves the layout, which labels must not move again
        fig.set_layout_engine("none")
        for ax in axes.flat:
            x, y = ax.lines[0].get_data()
            _place_labels(ax, list(zip(x, y, CODES, strict=True)))
    return fig


def attribution_figure(shapley: pd.DataFrame, *, weight: str = "w4_gptq", kv: str = "evict"):
    """Loss from weights and from the cache per language, one weight level with eviction."""
    import matplotlib.pyplot as plt

    rows = shapley[(shapley.weight == weight) & (shapley.kv == kv)
                   & shapley.target.isin(CODES)]
    models = _models(rows)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(models), figsize=(7.2, 4.0), sharex=True, sharey=True,
                                 layout="constrained", squeeze=False)
        for ax, model in zip(axes[0], models, strict=True):
            cell = _complete(rows[rows.model == model], "target")
            for part, label, colour, shift in (("from_weight", "From 4-bit weights", BLUE, -0.19),
                                               ("from_cache", "From cache eviction", ORANGE,
                                                0.19)):
                y = [i + shift for i in range(len(cell))]
                ax.barh(y, 100 * cell[part], height=0.32, color=colour, label=label)
                ax.hlines(y, 100 * cell[part + "_low"], 100 * cell[part + "_high"], color=INK,
                          linewidth=0.9)
            ax.axvline(0, color=MUTED, linewidth=1)
            _language_axis(ax)
            ax.set_title(f"Qwen2.5-{size_name(model)}")
        fig.supxlabel("Share of the Belebele accuracy loss (points)", fontsize=9)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncols=2)
    return fig


def speed_figure(spec: pd.DataFrame):
    """Speedup from speculative decoding per language, one panel per model and weight level.

    Weights are simulated, so times are comparable only inside a panel. The dashed line is
    equal time: left of it, speculative decoding is slower.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    panels = [(m, w) for m in _models(spec) for w in WEIGHTS
              if ((spec.model == m) & (spec.weight == w)).any()]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 3.9), sharex=True, sharey=True,
                                 layout="constrained", squeeze=False)
        handles = {}
        for ax, (model, weight) in zip(axes[0], panels, strict=True):
            ax.axvline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            rows = spec[(spec.model == model) & (spec.weight == weight)]
            for kv, label, colour, marker, shift in (
                    ("full", "Full cache", BLUE, "o", -0.17),
                    ("evict", "Eviction to 256 tokens", ORANGE, "s", 0.17)):
                if not (rows.kv == kv).any():
                    continue
                cell = _complete(rows[rows.kv == kv])
                y = [i + shift for i in range(len(cell))]
                ax.hlines(y, cell.low, cell.high, color=colour, linewidth=1.6)
                handles[label], = ax.plot(cell.speedup, y, marker, color=colour, markersize=3.6,
                                          label=label)
            _language_axis(ax)
            ax.xaxis.set_major_locator(MultipleLocator(0.2))
            ax.set_title(f"{size_name(model)}, {WEIGHTS[weight]}")
        fig.supxlabel("Speedup from speculative decoding (plain time / speculative time)",
                      fontsize=9)
        fig.legend(handles.values(), handles.keys(), loc="outside upper right", ncols=2)
    return fig
