"""Figure: rho x 100 by layer for standardized HuBERT and Whisper, with bootstrap bands.

Reads the saved per-pair similarities in outputs/sims and writes
report/NLP_Project/figures/layer_curves.pdf.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from config import ROOT

SIMS_DIR = ROOT / "outputs" / "sims"
OUT_PATH = ROOT / "report" / "NLP_Project" / "figures" / "layer_curves.pdf"
B = 10000
CHUNK = 1000
SEED = 0
LAYERS = range(13)
PANELS = [
    ("EN-MEN-TR-3k", "MEN"),
    ("EN-SIMLEX-999", "SimLex-999"),
    ("EN-SimVerb-3500", "SimVerb-3500"),
    ("EN-MTurk-771", "MTurk-771 (dev)"),
]
MODELS = {"hubert": ("HuBERT", "#257de0"), "whisper": ("Whisper", "#f47230")}
REFS = {"phonetic": ("Phonetic", ":"), "w2v": ("word2vec", "--"), "glove": ("GloVe", "-.")}
INK, MUTED, GRID = "#333333", "#6b6b6b", "#e6e6e6"


def load(bench):
    """Join the sims files for one benchmark on pair_id."""
    out = None
    for src in ["hubert", "whisper", "phonetic", "baselines"]:
        df = pd.read_csv(SIMS_DIR / f"{src}_{bench}.csv", keep_default_na=False)
        if out is None:
            out = df
        else:
            df = df.drop(columns=["w1", "w2", "score"])
            n = len(out)
            out = out.merge(df, on="pair_id", how="inner", validate="1:1")
            assert len(out) == n == len(df), f"{bench}/{src}: pair sets differ"
    return out


def centered_ranks(a):
    r = rankdata(a, axis=-1)
    return r - r.mean(axis=-1, keepdims=True)


def spearman(rx, y):
    """Spearman of each row of y against centered ranks rx (same shape)."""
    ry = centered_ranks(y)
    return (rx * ry).sum(-1) / np.sqrt((rx**2).sum(-1) * (ry**2).sum(-1))


def layer_curves(df, rng):
    """Point rho and 95% bootstrap interval per model and layer (x 100)."""
    human = df["score"].to_numpy(float)
    cols = {(m, l): f"{m}_standardize_L{l}" for m in MODELS for l in LAYERS}
    point = {k: spearman(centered_ranks(human), df[c].to_numpy(float)) for k, c in cols.items()}
    boot = {k: np.empty(B) for k in cols}
    n = len(df)
    for start in range(0, B, CHUNK):
        size = min(CHUNK, B - start)
        idx = rng.integers(0, n, size=(size, n))
        rh = centered_ranks(human[idx])
        for k, c in cols.items():
            boot[k][start:start + size] = spearman(rh, df[c].to_numpy(float)[idx])
    out = {}
    for m in MODELS:
        p = np.array([point[(m, l)] for l in LAYERS])
        lo, hi = np.array([np.nanpercentile(boot[(m, l)], [2.5, 97.5]) for l in LAYERS]).T
        out[m] = (100 * p, 100 * lo, 100 * hi)
    return out


def main():
    rng = np.random.default_rng(SEED)
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.6), sharex=True)
    for ax, (bench, title) in zip(axes.flat, PANELS):
        df = load(bench)
        human = centered_ranks(df["score"].to_numpy(float))
        rho = lambda c: 100 * spearman(human, df[c].to_numpy(float))

        rand = np.array([rho(f"random_s{s}") for s in range(100)])
        mu, sd = rand.mean(), rand.std(ddof=1)
        ax.axhspan(mu - 2 * sd, mu + 2 * sd, color="#d9d9d9", lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)

        for col, (label, ls) in REFS.items():
            ax.axhline(rho(col), color=MUTED, lw=1.0, ls=ls, zorder=1)

        curves = layer_curves(df, rng)
        for m, (label, color) in MODELS.items():
            p, lo, hi = curves[m]
            ax.fill_between(LAYERS, lo, hi, color=color, alpha=0.18, lw=0, zorder=2)
            ax.plot(LAYERS, p, color=color, lw=2, marker="o", ms=3.5,
                    mec="white", mew=0.8, zorder=3)

        ax.set_title(f"{title}  (n = {len(df)})", loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xticks(list(LAYERS)[::2])
        print(f"{bench:18s} n={len(df):5d}  chance sd={sd:4.1f}  "
              + "  ".join(f"{m} max L{int(np.argmax(c[0]))}={c[0].max():.1f}"
                          for m, c in curves.items()))

    for ax in axes[1]:
        ax.set_xlabel("Layer")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Spearman $\rho \times 100$")

    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=3.5, mec="white", label=l)
               for l, c in MODELS.values()]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.0, ls=ls, label=l) for l, ls in REFS.values()]
    handles += [plt.matplotlib.patches.Patch(color="#d9d9d9", label="Chance ±2 sd")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    fig.savefig(OUT_PATH.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
