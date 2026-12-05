from evaluate import load_vectors, load_benchmark, find_valid_pairs
from phonetic_control import load_cmudict, create_phone_mapping, build_word2phones
from baselines import load_glove, load_word2vec
from pathlib import Path
import pandas as pd
from config import MIN_COUNT, VOCAB_SOURCES, TAG, EMBED_PATH, ROOT

def main():
    DATA = ROOT / "data"
    BENCHMARK_PATH = DATA / 'benchmarks'
    BENCHMARKS = sorted(list(BENCHMARK_PATH.rglob("*.txt")))
    OUTPUT_DIR = DATA / "valid_pairs"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    words, _ = load_vectors(EMBED_PATH, min_count=MIN_COUNT)
    cmu_dict = load_cmudict()
    mapping = create_phone_mapping(cmu_dict)
    word2phones = build_word2phones(cmu_dict, mapping)
    words_glove, _ = load_glove()
    words_w2v ,  _ = load_word2vec()

    available = {"hubert": set(words),
                 "cmu": set(word2phones),
                 "glove": set(words_glove),
                 "w2v": set(words_w2v)}

    vocab = set.intersection(*[available[s] for s in VOCAB_SOURCES])

    summary_rows = []
    for benchmark in BENCHMARKS:
        benchmark_df, name = load_benchmark(benchmark)
        valid = find_valid_pairs(benchmark_df, vocab)
        valid.to_csv(OUTPUT_DIR / f"{TAG}_{name}.csv", index=False)
        summary_rows.append({"benchmark": name,
                            "n_pairs": len(valid),
                            "n_total": len(benchmark_df)})

    summary = pd.DataFrame(summary_rows)
    print(summary)
    summary.to_csv(OUTPUT_DIR / f"summary_{TAG}.csv", index=False)

if __name__ == '__main__':
    main()