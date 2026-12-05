import numpy as np
import pandas as pd
from scipy.stats import rankdata
from config import ROOT

SIMS_DIR = ROOT / "outputs" / "sims"
OUT_PATH = ROOT / "outputs" / "bootstrap_v1.csv"
B = 10000
CHUNK = 1000
SEED = 0
DEV = "EN-MTurk-771"

COLS = {
    "hubert":   "hubert_standardize_L9",
    "whisper":  "whisper_standardize_L12",
    "phonetic": "phonetic",
    "glove":    "glove",
    "w2v":      "w2v",
    }
DIFFS = [("whisper", "hubert"), ("hubert", "phonetic"), ("whisper", "phonetic")]
SOURCES = ["hubert", "whisper", "phonetic", "baselines"]

def load_benchmark(bench):
    """Join the four sims files for one benchmark on pair_id."""
    out = None
    for src in SOURCES:
        df = pd.read_csv(SIMS_DIR / f"{src}_{bench}.csv", keep_default_na=False)
        if out is None:
            out = df[["pair_id", "score"]]
        keep = ["pair_id"] + [c for c in COLS.values() if c in df.columns]
        n_before = len(out)
        out = out.merge(df[keep], on="pair_id", how="inner", validate="1:1")
        assert len(out) == n_before == len(df), f"{bench}/{src}: pair sets differ"
    return out

def centered_ranks(a):
    """Rank each row of a (B, n) array, then subtract the row mean."""
    r = rankdata(a, axis=1)
    return r - r.mean(axis=1, keepdims=True)

def spearman_rows(x, y):
    """Spearman rho for each row of two (B, n) arrays (Pearson on ranks)."""
    rx, ry = centered_ranks(x), centered_ranks(y)
    return (rx * ry).sum(1) / np.sqrt((rx**2).sum(1) * (ry**2).sum(1))

def bootstrap(df, rng):
    """B resampled rhos per model; every model uses the same indices (paired)."""
    n = len(df)
    human = df["score"].to_numpy()
    sims = {name: df[col].to_numpy() for name, col in COLS.items()}
    boot = {name: np.empty(B) for name in COLS}
    for start in range(0, B, CHUNK):
        size = min(CHUNK, B - start)
        idx = rng.integers(0, n, size=(size, n))
        h = human[idx]
        for name, s in sims.items():
            boot[name][start:start + size] = spearman_rows(s[idx], h)
    return boot

def ci(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return 100 * lo, 100 * hi

def main():
    rng = np.random.default_rng(SEED)
    benches = sorted(p.stem.removeprefix("hubert_") for p in SIMS_DIR.glob("hubert_*.csv"))
    rows = []
    for bench in benches:
        df = load_benchmark(bench)
        n = len(df)
        human = df["score"].to_numpy()[None]
        point = {name: spearman_rows(df[col].to_numpy()[None], human)[0]
                for name, col in COLS.items()}
        boot = bootstrap(df, rng)

        for name in COLS:
            lo, hi = ci(boot[name])
            rows.append(dict(benchmark=bench, comparison=name, rho=100 * point[name],
                            lo=lo, hi=hi, p=np.nan, n_pairs=n, dev=bench == DEV))
        for a, b in DIFFS:
            d = boot[a] - boot[b]
            lo, hi = ci(d)
            p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))  # two-sided
            rows.append(dict(benchmark=bench, comparison=f"{a}-{b}",
                            rho=100 * (point[a] - point[b]),
                            lo=lo, hi=hi, p=p, n_pairs=n, dev=bench == DEV))
        print(f"{bench:20s} n={n:5d}  hubert={100*point['hubert']:5.1f}  "
              f"whisper={100*point['whisper']:5.1f}")

    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"saved {OUT_PATH}")

if __name__ == "__main__":
    main()