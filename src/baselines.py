import torch
import numpy as np
import gensim.downloader as api
from gensim.models import KeyedVectors
from evaluate import pair_sims, rhos_from_sims, load_pair_files, load_benchmark, find_valid_pairs, evaluate, save_sims
from config import W2V_PATH, TAG, ROOT
import pandas as pd

def kv_to_stack(kv):
    words = list(kv.index_to_key)
    stack = kv.vectors[:, None, :]
    return words, stack

def random_vectors(words, seed=0, dim=768):
    n_words = len(words)
    ran_word_stack = np.random.default_rng(seed).standard_normal((n_words, 1, dim)).astype(np.float32)
    return ran_word_stack

def load_glove():
    kv = api.load("glove-wiki-gigaword-300")
    words, stack = kv_to_stack(kv)
    return words, stack


def load_word2vec(model_path=W2V_PATH):
    if not model_path:
        raise FileNotFoundError(f"{model_path} not found; run train_word2vec.py first")
    kv = KeyedVectors.load(str(model_path))
    words, stack = kv_to_stack(kv)
    return words, stack

def make_row(model, name, rho, pairs, tag=TAG):
    return {"model": model, "norm": None, "benchmark": name, "layer": 0,
            "rho": rho, "n_pairs": len(pairs), "tag": tag}

def main():
    OUTPUT_DIR = ROOT / "outputs"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SIMS_DIR = OUTPUT_DIR / "sims"
    SIMS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARKS = sorted((ROOT / "data" / "benchmarks").rglob("*.txt"))
    VER = "v2"
    SEEDS = range(100)

    pair_sets = load_pair_files()
    results = []
    sim_cols = {name: {} for name, _ in pair_sets}

    # random vectors
    pair_words = sorted(set().union(*[set(p['w1']) | set(p['w2']) for _, p in pair_sets]))
    for seed in SEEDS:
        stack_rand = random_vectors(pair_words, seed=seed)
        for name, pairs in pair_sets:
            sims = pair_sims(pair_words, stack_rand, pairs)
            rho = rhos_from_sims(sims, pairs['score'].to_numpy())[0]
            sim_cols[name][f"random_s{seed}"] = sims[:, 0]
            results.append(make_row(f"random_s{seed}", name, rho, pairs))

    # text baselines on the shared pairs
    words_glove, stack_glove = load_glove()
    words_w2v, stack_w2v = load_word2vec()
    for model, words, stack in [("glove", words_glove, stack_glove),
                                ("w2v", words_w2v, stack_w2v)]:
        for name, pairs in pair_sets:
            sims = pair_sims(words, stack, pairs)
            rho = rhos_from_sims(sims, pairs['score'].to_numpy())[0]
            sim_cols[name][model] = sims[:, 0]
            results.append(make_row(model, name, rho, pairs))

    for name, pairs in pair_sets:
        save_sims(sim_cols[name], pairs, SIMS_DIR / f"baselines_{name}.csv")

    # glove sanity check
    glove_vocab = set(words_glove)
    for benchmark in BENCHMARKS:
        benchmark_df, name = load_benchmark(benchmark)
        pairs = find_valid_pairs(benchmark_df, glove_vocab)
        rho = evaluate(words_glove, stack_glove, pairs)[0]
        results.append(make_row("glove_full", name, rho, pairs, tag="full"))

    out_path = OUTPUT_DIR / f"results_baselines_{VER}.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved to {out_path}")



if __name__ == '__main__':
    main()