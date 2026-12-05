from nltk.corpus import cmudict
import Levenshtein
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from evaluate import load_pair_files, save_sims
from config import TAG, ROOT

def load_cmudict():
    return cmudict.dict()

def create_phone_mapping(cmu_dict):
    phones = sorted(set([y.rstrip("012") for x in list(cmu_dict.values()) for y in x[0]]))
    char_mapping = {p: chr(65 + i) for i, p in enumerate(phones)}
    return char_mapping

def encode(pron, mapping):
    return "".join(mapping[p.rstrip("012")] for p in pron)

def build_word2phones(cmu_dict, mapping):
    return {w: encode(prons[0], mapping) for w, prons in cmu_dict.items()}

def phonetic_similarity(s1, s2):
    return 1-Levenshtein.distance(s1, s2) / max(len(s1), len(s2))

# def evaluate_phonetic(pairs, word2phones):
#     scores = []
#     sims = []
#     skips = 0

#     for items in pairs.itertuples():
#         if items.w1 not in word2phones or items.w2 not in word2phones:
#             skips += 1
#             continue
#         s1 = word2phones[items.w1]
#         s2 = word2phones[items.w2]
#         sim = phonetic_similarity(s1, s2)
#         sims.append(sim)
#         scores.append(items.score)

#     print(f"Skipped {skips} pairs")
#     rho = stats.spearmanr(sims, scores).statistic*100

#     return rho

def phonetic_sims(pairs, word2phones):
    """
    ---Parameters---
        pairs: pair DataFrame (w1, w2, score); both words must be in word2phones
        word2phones: word -> encoded phone string
    ---returns---
        sims: phonetic similarity per pair, shape (n_pairs,), same row order as pairs
    """
    return np.array([phonetic_similarity(word2phones[r.w1], word2phones[r.w2])
                    for r in pairs.itertuples()])


def main():
    OUTPUT_DIR = Path(ROOT / "outputs")
    SIMS_DIR = OUTPUT_DIR / "sims"
    SIMS_DIR.mkdir(parents=True, exist_ok=True)
    VER = "v2"

    pair_sets = load_pair_files(TAG)
    results = []
    cmu_dict = load_cmudict()
    mapping = create_phone_mapping(cmu_dict)
    word2phones = build_word2phones(cmu_dict, mapping)

    for benchmark_name, valid_pairs in pair_sets:
        sims = phonetic_sims(valid_pairs, word2phones)
        rho = stats.spearmanr(sims, valid_pairs['score']).statistic*100
        save_sims({"phonetic": sims}, valid_pairs,
                   SIMS_DIR / f"phonetic_{benchmark_name}.csv")

        results.append({"model": "phonetic", "norm": None,
                        "benchmark": benchmark_name,
                        "layer": -1, "rho": rho,
                        "n_pairs": len(valid_pairs),
                        "tag": TAG
                        })

    out_path = OUTPUT_DIR / f"results_phonetic_{VER}.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved to {out_path}")
if __name__ == '__main__':
    main()