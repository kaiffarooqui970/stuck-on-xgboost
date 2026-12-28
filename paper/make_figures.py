"""The two figures of the paper, drawn from results/summary.json and numbers.json.

    python paper/make_figures.py [path to the project folder]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
S = json.loads((ROOT / "results/summary.json").read_text())
X = json.loads((HERE / "numbers.json").read_text())
(HERE / "figures").mkdir(exist_ok=True)
PLAIN, EXTRA = "list", "hint"
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#7a7a7a", "#191919", "#555555"   # checked for colour-blind readers
WIDTH = 7.7 / 2.54                                                                       # one column of the paper
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.edgecolor": "#bbbbbb", "axes.linewidth": .6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf")
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------- Figure 1: which model made the final predictions ----------
names = [("table", "Table model"), ("catboost", "CatBoost"), ("xgboost", "XGBoost"), ("boosted", "Other boosted\ntrees"),
         ("other", "Other or\nunclear"), ("failed", "No valid file")]
n = {PLAIN: X["n_plain"], EXTRA: X["n_extra"]}
fig, ax = plt.subplots(figsize=(WIDTH, 2.5), layout="constrained")
for i, (key, _) in enumerate(names):
    for arm, colour, dy in ((PLAIN, BLUE, -.19), (EXTRA, ORANGE, .19)):
        v = 100 * X["groups"][arm].get(key, 0) / n[arm]
        ax.barh(i + dy, v, height=.34, color=colour)
        ax.text(v + 1, i + dy, f"{v:.0f}%", va="center", ha="left", fontsize=7.5,
                fontweight="bold" if key == "table" else "normal")
ax.set_yticks(range(len(names)), [label for _, label in names])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.invert_yaxis()
ax.set_xlim(0, 66)
ax.set_xticks([0, 20, 40, 60], ["0", "20", "40", "60%"])
ax.tick_params(length=0)
ax.grid(axis="x", color="#e6e6e6", linewidth=.6)
ax.set_axisbelow(True)
ax.set_xlabel("Share of runs")
ax.legend(handles=[Patch(color=BLUE, label=f"Plain prompt ({n[PLAIN]} runs)"),
                   Patch(color=ORANGE, label=f"With extra line ({n[EXTRA]} runs)")],
          loc="lower right", bbox_to_anchor=(1.02, .0), frameon=False, fontsize=7.5, handlelength=1, handleheight=.8,
          borderaxespad=.2)
save(fig, "fig_models")

# ---------- Figure 2: accuracy lost, default models and agents ----------
label = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
         "hist_gradient_boosting": "Histogram boosting", "xgboost": "XGBoost", "lightgbm": "LightGBM",
         "catboost": "CatBoost", "tabicl": "TabICL (table model)", "tabpfn": "TabPFN (table model)"}
points = [(label[m], c, GREY, "o") for m, c in S["reference"]["mean_lost"].items()]
points += [("Agents, plain prompt", S["lost"]["all"][PLAIN]["mean"], BLUE, "D"),
           ("Agents, with extra line", S["lost"]["all"][EXTRA]["mean"], ORANGE, "D")]
points.sort(key=lambda p: p[1]["est"])
fig, ax = plt.subplots(figsize=(WIDTH, 2.55), layout="constrained")
for i, (_, c, colour, marker) in enumerate(points):
    ax.plot([c["lo"], c["hi"]], [i, i], color=colour, linewidth=1.8, solid_capstyle="round", zorder=2)
    ax.plot(c["est"], i, marker, color=colour, markersize=5.6 if marker == "o" else 5.4, markeredgecolor="white",
            markeredgewidth=.7, zorder=3)
    text = f"{c['est']:.3f}".replace("-", "\u2212")
    ax.text(.0815, i, text, va="center", ha="right", fontsize=7.5, fontweight="bold" if marker == "D" else "normal")
ax.set_yticks(range(len(points)), [p[0] for p in points])
for t, p in zip(ax.get_yticklabels(), points):
    if p[3] == "D":
        t.set_fontweight("bold")
ax.invert_yaxis()
ax.axvline(0, color="#999999", linewidth=.8, zorder=1)
ax.set_xlim(-.008, .082)
ax.set_xticks([0, .02, .04, .06], ["0", "0.02", "0.04", "0.06"])
ax.tick_params(length=0)
ax.grid(axis="x", color="#e6e6e6", linewidth=.6)
ax.set_axisbelow(True)
ax.set_xlabel("Accuracy lost (AUC); less is better")
save(fig, "fig_lost")
