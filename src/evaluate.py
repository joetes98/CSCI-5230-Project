import torch
import numpy as np
from pathlib import Path
import pandas as pd
from scipy import stats
from config import MIN_COUNT, TAG, EMBED_PATH, WHISPER_EMBED_PATH, ROOT


def load_vectors(path, min_count=5):
    """
    ---Parameters---
        path: file path for model hidden state vectors
        min_count: frequency threshold for word vector selection

    ---returns---
        words: list of words
        stack: mean embedding vector for each word
    """
    embeddings = torch.load(path, weights_only=False)
    sums = embeddings['sums']
    counts = embeddings['counts']

    means = {w: sums[w]/counts[w] for w in sums if counts[w] >= min_count }
    words = list(means)
    stack = np.stack([x for x in means.values()]).astype(np.float32)

    return words, stack

def normalize(stack, mode):
    """
    ---Parameters---
        stack: mean embedding vector for each word
        mode:
            raw: raw stack (same as input)
            center: stack-mean
            standardize: (stack-mean)/std
    ---returns---
        normalized_stack
    """
    if mode == "raw":
        return stack
    elif mode == "center":
        return stack - np.mean(stack, axis=0)
    elif mode == "standardize":
        return (stack - np.mean(stack, axis=0))/np.std(stack, axis=0)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

def load_benchmark(path):
    """
    ---Parameters---
        path: path to benchmark.txt file
    ---returns---
        benchmark_df: DataFrame (w1, w2, score)
    """
    benchmark_df = pd.read_csv(path, sep='\t', header=None, names=['w1', 'w2', 'score'])
    benchmark_df['w1'] = benchmark_df['w1'].str.lower()
    benchmark_df['w2'] = benchmark_df['w2'].str.lower()

    return benchmark_df, path.stem

def find_valid_pairs(benchmark_df, vocab):
    """
    ---Parameters---
        benchmark_df: DataFrame (w1, w2, score) from load_benchmark
        vocab: words with vectors (list or set)
    ---returns---
        valid_pairs: rows where both w1 and w2 are in vocab, index reset to 0..n-1
     """
    mask = benchmark_df['w1'].isin(vocab) & benchmark_df['w2'].isin(vocab)
    valid_pairs = benchmark_df[mask].reset_index(drop=True)

    return valid_pairs

# def evaluate(words, stack, pairs):
#     """
#     ---Parameters---
#         words: list of vocabulary words; words[i] is the word for stack[i]
#         stack: (normalized) mean embedding vectors, shape (n_words, n_layers, dim)
#         pairs: benchmark DataFrame with columns w1, w2, score (human rating),
#                already filtered so both words are in words (see find_valid_pairs)
#     ---returns---
#         rhos: Spearman rho x 100 between cosine similarity and human score,
#             one per layer, shape (n_layers,)
#       """
#     index = {w: i for i, w in enumerate(words)}

#     idx1 = pairs['w1'].map(index).to_numpy()
#     idx2 = pairs['w2'].map(index).to_numpy()
#     scores = pairs['score'].to_numpy()

#     A = stack[idx1]; B = stack[idx2]
#     dot = (A*B).sum(axis=-1)
#     normA = np.linalg.norm(A, axis=-1)
#     normB = np.linalg.norm(B, axis=-1)
#     sims = dot/(normA*normB)

#     n_layers = stack.shape[1]
#     rhos = np.zeros(n_layers)
#     for l in range(n_layers):
#         rhos[l] = stats.spearmanr(sims[:, l], scores).statistic*100

#     return rhos

def pair_sims(words, stack, pairs):
    """
    ---Parameters---
        words: list of vocabulary words; words[i] is the word for stack[i]
        stack: (normalized) mean embedding vectors, shape (n_words, n_layers, dim)
        pairs: benchmark DataFrame with columns w1, w2, score,
                already filtered so both words are in words
    ---returns---
        sims: cosine similarity per pair per layer, shape (n_pairs, n_layers)
    """
    index = {w: i for i, w in enumerate(words)}

    idx1 = pairs['w1'].map(index).to_numpy()
    idx2 = pairs['w2'].map(index).to_numpy()

    A = stack[idx1]; B = stack[idx2]
    dot = (A*B).sum(axis=-1)
    normA = np.linalg.norm(A, axis=-1)
    normB = np.linalg.norm(B, axis=-1)

    return dot/(normA*normB)

def rhos_from_sims(sims, scores):
    """
    ---Parameters---
        sims: cosine similarities, shape (n_pairs, n_layers)
        scores: human ratings, shape (n_pairs,)
    ---returns---
        rhos: Spearman rho x 100 per layer, shape (n_layers,)
    """
    n_layers = sims.shape[1]
    rhos = np.zeros(n_layers)
    for l in range(n_layers):
        rhos[l] = stats.spearmanr(sims[:, l], scores).statistic*100

    return rhos

def evaluate(words, stack, pairs):
    """
    ---Parameters---
        words, stack, pairs: see pair_sims
    ---returns---
        rhos: Spearman rho x 100 between cosine similarity and human score,
            one per layer, shape (n_layers,)
    """
    sims = pair_sims(words, stack, pairs)

    return rhos_from_sims(sims, pairs['score'].to_numpy())

def save_sims(sim_cols, pairs, path):
    """
    ---Parameters---
        sim_cols: dict {column_name: array of shape (n_pairs,)}
        pairs: the benchmark's pair DataFrame (w1, w2, score), same row order as the sims
        path: output CSV path
    ---returns---
        None; writes pair_id, w1, w2, score, then one column per entry in sim_cols
    """
    df = pairs[['w1', 'w2', 'score']].reset_index(drop=True)
    df.insert(0, 'pair_id', range(len(df)))
    df = pd.concat([df, pd.DataFrame(sim_cols)], axis=1)
    df.to_csv(path, index=False)

def load_pair_files(tag=TAG):
    """
    ---Parameters---
        tag: vocab configuration tag from config (selects data/valid_pairs/{tag}_*.csv)
    ---returns---
        pair_sets: list of (benchmark_name, pairs DataFrame), sorted by name
    """
    pair_dir = ROOT / "data" / "valid_pairs"
    pair_files = sorted(pair_dir.glob(f"{tag}_*.csv"))
    if not pair_files:
        raise FileNotFoundError(f"No pair files for tag {tag!r} in {pair_dir}; run build_valid_pairs.py first")

    return [(f.stem.removeprefix(f"{tag}_"), pd.read_csv(f, keep_default_na=False))
            for f in pair_files]


def main():
    MODES = ['raw', 'center', 'standardize']
    MODELS = [("hubert", EMBED_PATH), ("whisper", WHISPER_EMBED_PATH)]
    OUTPUT_DIR = Path(ROOT / "outputs")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SIMS_DIR = OUTPUT_DIR / "sims"
    SIMS_DIR.mkdir(parents=True, exist_ok=True)
    VER = "v2"

    pair_sets = load_pair_files(TAG)
    
    for model_name, model_path in MODELS:
        results = []
        sim_cols = {name: {} for name, _ in pair_sets}
        print(f"Loading vectors for {model_name}...")
        words, stack = load_vectors(model_path, min_count=MIN_COUNT)
        print(f"Num Words: {len(words)}, Stack Shape: {stack.shape}")

        for mode in MODES:
            print(f"Mode: {mode}")
            stack_norm = normalize(stack, mode)

            for benchmark_name, valid_pairs in pair_sets:
                sims = pair_sims(words, stack_norm, valid_pairs)
                rhos = rhos_from_sims(sims, valid_pairs['score'].to_numpy())

                for l, rho in enumerate(rhos):
                    sim_cols[benchmark_name][f"{model_name}_{mode}_L{l}"] = sims[:, l]
                    results.append({"model": model_name, "norm": mode,
                                    "benchmark": benchmark_name, "layer": l,
                                    "rho": rho, "n_pairs": len(valid_pairs),
                                    "tag": TAG
                                    })

        out_path = OUTPUT_DIR / f"results_{model_name}_{VER}.csv"
        pd.DataFrame(results).to_csv(out_path, index=False)
        print(f"Saved to {out_path}")

        for benchmark_name, valid_pairs in pair_sets:
            save_sims(sim_cols[benchmark_name], valid_pairs,
                      SIMS_DIR / f"{model_name}_{benchmark_name}.csv")
        print(f"Saved sims to {SIMS_DIR}")

if __name__ == "__main__":
    main()