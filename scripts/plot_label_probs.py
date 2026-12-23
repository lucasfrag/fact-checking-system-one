#!/usr/bin/env python3
"""Gráficos da comparação entre modelos (lê comparison.json, de compare_label_probs.py, e os metrics.json).

Precisa de matplotlib, que não está em envs/jev (o python3 do miniconda base tem).

    python3 scripts/compare_label_probs.py && python3 scripts/plot_label_probs.py

Saída (PNG e PDF) em results/label_probs/figures/: agreement, error, kl.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from compare_label_probs import DATASETS, MODELS, ROOT

OUT = ROOT / "figures"
DS = {"averitec": "AVeriTeC", "fever": "FEVER", "liar": "LIAR", "scifact": "SciFact", "climatefever": "Climate-FEVER"}
NAME = {"qwen3-8b": "Qwen3-8B", "gemma4-e4b": "Gemma-4-E4B", "open-jev-9b": "Open-Jev-9B"}
SHORT = {"qwen3-8b": "Qwen", "gemma4-e4b": "Gemma", "open-jev-9b": "Open-Jev"}
COLOR = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894"]))
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
RIGHT, WRONG, DIFF = "#257de0", "#f47230", "#dcdcdc"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "pdf.fonttype": 42, "savefig.dpi": 200})


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def header(fig, title, sub):
    h = fig.get_figheight()
    fig.text(0.015, 1 - 0.12 / h, title, fontsize=13, weight="bold", va="top")
    fig.text(0.015, 1 - 0.42 / h, sub, color=INK2, va="top")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", facecolor="white")
    print(OUT / f"{name}.png")


def agreement(res):
    fig, axes = plt.subplots(len(DS), 1, figsize=(8, 8.6), sharex=True)
    for ax, (ds, title) in zip(axes, DS.items()):
        rows = [(" × ".join(SHORT[m] for m in k.split("|")), r) for k, r in res[ds]["pairs"].items()]
        rows.append(("os 3 modelos", res[ds]["all"]))
        for y, (_, r) in enumerate(rows):
            wrong = 100 * r["n_wrong_agree"] / r["n"]
            agree = 100 * r["agreement"]
            for left, width, c in ((0, agree - wrong, RIGHT), (agree - wrong, wrong, WRONG), (agree, 100 - agree, DIFF)):
                ax.barh(y, width, left=left, height=0.66, color=c, edgecolor="white", linewidth=1.5)
            ax.text(101.5, y, f"{100 * r['error_given_agree']:.1f}%".replace(".", ","), va="center")
        ax.set_yticks(range(len(rows)), [n for n, _ in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(f"{title}  (n = {res[ds]['all']['n']})", loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        clean(ax)
    axes[0].text(101.5, -0.95, "erro entre\nos iguais", color=INK2, fontsize=8, va="bottom")
    axes[-1].set_xlabel("% dos claims")
    header(fig, "Concordância entre os modelos e acerto quando concordam",
           "Cada barra divide todos os claims do dataset; concordar = mesmo rótulo de maior probabilidade")
    fig.legend(handles=[Patch(color=RIGHT, label="concordam e acertam"), Patch(color=WRONG, label="concordam e erram"),
                        Patch(color=DIFF, label="discordam")],
               loc="upper left", bbox_to_anchor=(0.008, 1 - 0.62 / 8.6), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.2, right=0.87, top=0.865, bottom=0.06, hspace=0.5)
    save(fig, "agreement")


def error(res):
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for y, ds in enumerate(DS):
        xs = [100 * res[ds]["all"]["error_given_agree"]]
        for k, m in enumerate(MODELS):
            acc = json.loads((ROOT / m / ds / DATASETS[ds] / "metrics.json").read_text())["accuracy"]
            xs.append(100 * (1 - acc))
            ax.plot(xs[-1], y, "o", ms=10, color=COLOR[m], mec="white", mew=1.5, zorder=3)
        ax.plot(xs[0], y, "D", ms=9, color=INK, mec="white", mew=1.5, zorder=4)
        ax.plot([min(xs), max(xs)], [y, y], color="#cfcfcf", lw=2, zorder=1)
        ax.text(xs[0] - 1.6, y, f"{xs[0]:.1f}%".replace(".", ","), ha="right", va="center")
    ax.set_yticks(range(len(DS)), DS.values())
    ax.set_ylim(len(DS) - 0.5, -0.5)
    ax.set_xlim(0, 80)
    ax.set_xlabel("% de erro")
    ax.grid(axis="x", color=GRID, lw=0.8)
    clean(ax)
    header(fig, "Erro de cada modelo sozinho e quando os 3 concordam",
           "Círculos: erro em todos os claims. Losango: erro só nos claims em que os 3 dão o mesmo rótulo")
    dot = lambda c, mk, l: Line2D([], [], color=c, marker=mk, ls="", ms=8, label=l)
    fig.legend(handles=[dot(COLOR[m], "o", NAME[m]) for m in MODELS] + [dot(INK, "D", "os 3 concordam")],
               loc="upper left", bbox_to_anchor=(0.008, 1 - 0.62 / 3.9), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.75, bottom=0.13)
    save(fig, "error")


def kl(res):
    fig, axes = plt.subplots(1, len(DS), figsize=(11, 3.5))
    vmax = max(v for d in res.values() for r in d["pairs"].values() for v in (r["kl_ab"], r["kl_ba"]))
    for ax, (ds, title) in zip(axes, DS.items()):
        M = [[float("nan")] * len(MODELS) for _ in MODELS]
        for k, r in res[ds]["pairs"].items():
            a, b = (MODELS.index(m) for m in k.split("|"))
            M[a][b], M[b][a] = r["kl_ab"], r["kl_ba"]
        im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax)
        for i in range(len(MODELS)):
            for j in range(len(MODELS)):
                if i == j:
                    ax.text(j, i, "–", ha="center", va="center", color=INK2)
                else:
                    ax.text(j, i, f"{M[i][j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=10,
                            color="white" if M[i][j] > 0.42 * vmax else INK)
        for e in (0.5, 1.5):
            ax.axhline(e, color="white", lw=2)
            ax.axvline(e, color="white", lw=2)
        ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS])
        ax.set_yticks(range(len(MODELS)), [SHORT[m] for m in MODELS] if ax is axes[0] else [""] * len(MODELS))
        ax.tick_params(axis="x", colors=INK)
        ax.set_title(title)
        ax.set_xlabel("Q")
        clean(ax)
    axes[0].set_ylabel("P")
    header(fig, "Divergência KL(P‖Q) entre as distribuições sobre os rótulos",
           "Média por claim, em nats. Linha = P, coluna = Q; a medida não é simétrica")
    fig.subplots_adjust(left=0.085, right=0.92, top=0.76, bottom=0.1, wspace=0.12)
    box = axes[-1].get_position()
    cb = fig.colorbar(im, cax=fig.add_axes([0.935, box.y0, 0.012, box.height]))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    save(fig, "kl")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = json.loads((ROOT / "comparison.json").read_text())
    agreement(data)
    error(data)
    kl(data)
