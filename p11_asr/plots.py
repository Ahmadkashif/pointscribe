"""Every plot in the report, drawn from the JSON files in outputs/.

What it is: one function per picture. A picture whose results are missing is
skipped and named, never drawn from made-up numbers.

Why it exists in a voice agent: the trade between names and ordinary words is
easier to see than to read.
"""
from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p11_asr import OUTPUT_DIR, store

BLUE, RED, GREY, GREEN, GOLD, VIOLET = "#2563a8", "#c0392b", "#8a8f98", "#2e7d57", "#b7791f", "#6b4ca3"
SHORT = {"greedy": "greedy", "beam": "beam", "lm": "+ LM, library", "hotwords": "+ hotwords", "safe": "+ safe hotwords",
         "our-lm": "+ LM, our beam", "phrase": "+ name boost", "lexicon-lm": "+ names in the LM", "both": "+ names in LM, boosted",
         "sounds": "+ sounds-like, w 4", "sounds-w1": "+ sounds-like, w 1"}
CURVES = {"hotwords": GREY, "safe": GOLD, "phrase": VIOLET, "both": GREEN, "sounds": BLUE}
DARK_BELOW = 2.9                # WER in %, where the grid's blue needs white text


def _axes(width: float = 7.0, height: float = 3.8):
    figure, ax = plt.subplots(figsize=(width, height))
    ax.spines[["top", "right"]].set_visible(False)
    return figure, ax


def _finish(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{name}.png", dpi=130)
    plt.close(figure)


def lm_grid() -> None:
    """dev-clean WER for each alpha and beta."""
    g = store.load("tune_lm")
    wer = 100 * np.array(g["wer"])
    figure, ax = plt.subplots(figsize=(7.0, 4.6))
    picture = ax.imshow(wer, cmap="Blues_r", aspect="auto", vmax=np.percentile(wer, 80))
    for i, j in np.ndindex(*wer.shape):
        ax.text(j, i, f"{wer[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if wer[i, j] < DARK_BELOW else "black")
    i, j = g["alphas"].index(g["alpha"]), g["betas"].index(g["beta"])
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=RED, linewidth=2.5))
    ax.set(xticks=range(len(g["betas"])), xticklabels=[f"{b:g}" for b in g["betas"]], yticks=range(len(g["alphas"])),
           yticklabels=[f"{a:g}" for a in g["alphas"]], xlabel="beta, paid per word", ylabel="alpha, trust in the text",
           title="WER on 1 hour of dev-clean, %. The red box is the choice")
    figure.colorbar(picture, label="WER, %")
    _finish(figure, "lm_grid")


def tradeoff() -> None:
    """Dev: what each boost weight buys, and what it costs in ordinary words."""
    t = store.load("tune_boost")
    figure, ax = _axes(7.4, 4.2)
    for mode, color in CURVES.items():
        rows = t["curves"][mode]
        ax.plot([100 * r["wer"] for r in rows], [100 * r["net"] for r in rows], "o-", color=color, label=SHORT[mode].split(",")[0])
        c = t["chosen"][mode]
        ax.plot(100 * c["wer"], 100 * c["net"], "o", color=color, markersize=12, markerfacecolor="none", markeredgewidth=2)
    ax.set(xlabel="dev-clean WER, % (cost)", ylabel="net names right, % (gain)",
           title="Dev only. Each dot is one boost weight. Rings are the choices")
    ax.legend(frameon=False, fontsize=8)
    _finish(figure, "tradeoff")


def modes() -> None:
    """Test: names right beside WER on audiobooks."""
    t = store.load("test")
    names = list(t["charting"])[::-1]
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    n = [t["charting"][m]["names"] for m in names]
    colors = [BLUE if m == t["headline"] else GREY for m in names]
    left.barh(names, [100 * r["rate"] for r in n], color=colors,
              xerr=[[100 * (r["rate"] - r["low"]) for r in n], [100 * (r["high"] - r["rate"]) for r in n]], ecolor="black", capsize=2)
    left.set(yticks=range(len(names)), yticklabels=[SHORT[m] for m in names], xlabel="point names right, %", xlim=(0, 100),
             title="Synthetic voices, 150 sentences")
    wer = [100 * t["speech"][m]["wer"] for m in names]
    right.barh(names, wer, color=colors)
    for k, w in enumerate(wer):
        right.text(w + 0.03, k, f"{w:.2f}", va="center", fontsize=8)
    right.set(xlabel="WER, %", title="LibriSpeech test-clean, human voices", xlim=(0, 1.2 * max(wer)))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    _finish(figure, "modes")


def styles() -> None:
    """The same names, said as the rules' author wrote them and as an English voice guessed them."""
    t = store.load("misread")["test"]
    names = ["lm", "lexicon-lm", "phrase", "both", "sounds-w1", "sounds"]
    figure, ax = _axes(7.6, 3.8)
    for shift, style, color, label in ((-0.2, "trained", BLUE, "sounds written by hand"),
                                       (0.2, "misread", GOLD, "misread by an English voice")):
        ax.bar(np.arange(len(names)) + shift, [100 * t[style][m]["names"]["rate"] for m in names], 0.38, color=color, label=label)
    ax.set(xticks=range(len(names)), ylabel="names right, %", ylim=(0, 100), title="Test sentences, by how the voices say the names")
    ax.set_xticklabels([SHORT[m] for m in names], rotation=15, fontsize=8)
    ax.legend(frameon=False)
    _finish(figure, "styles")


def sizes() -> None:
    t = store.load("sizes")
    figure, ax = _axes(6.4, 3.6)
    for key, label, color in (("inside", "names in the lexicon", BLUE), ("common", "the first 40 points", GOLD)):
        ax.plot(list(t), [100 * v[key]["rate"] for v in t.values()], "o-", color=color, label=label)
    ax.plot(list(t), [100 * v["all"]["names"]["rate"] for v in t.values()], "o:", color=GREY, label="every name said")
    ax.set(xlabel="points in the lexicon", ylabel="names right, %", ylim=(0, 100), title="A longer list has more look-alikes")
    ax.legend(frameon=False)
    _finish(figure, "sizes")


def training() -> None:
    """Dev CER by step for every model trained here."""
    m = store.load("models")
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for ax, title, chosen in ((axes[0], "Trained heads on frozen encoders", [n for n in m if n.startswith("head-")]),
                              (axes[1], "From scratch", [n for n in m if not n.startswith("head-")])):
        for name, color in zip(chosen, (BLUE, GOLD, GREEN)):
            ax.plot([p["step"] for p in m[name]["log"]], [100 * p["cer"] for p in m[name]["log"]], "o-", color=color, label=name)
        ax.set(xlabel="step", ylabel="dev CER, %", title=title)
        ax.spines[["top", "right"]].set_visible(False)
        if chosen:
            ax.legend(frameon=False)
    _finish(figure, "training")


def layers() -> None:
    figure, ax = _axes(7.0, 3.4)
    for (name, weights), color in zip(store.load("layers").items(), (BLUE, GOLD, GREEN)):
        ax.plot(range(len(weights)), [100 * w for w in weights], "o-", color=color, label=name)
    ax.axhline(100 / 13, color=GREY, linestyle=":", label="equal shares")
    ax.set(xticks=range(13), xlabel="layer (0 is the input to the first transformer layer)", ylabel="learned weight, %",
           title="Which layers the head listens to")
    ax.legend(frameon=False)
    _finish(figure, "layers")


PLOTS = {f.__name__: f for f in (lm_grid, tradeoff, modes, styles, sizes, training, layers)}


def draw(only=None) -> list[str]:
    """Draw what has results. Returns the names drawn."""
    done = []
    for name, make in PLOTS.items():
        if only and name not in only:
            continue
        try:
            make()
            done.append(name)
        except FileNotFoundError as missing:
            print(f"skipped {name}: no {missing}")
    return done
