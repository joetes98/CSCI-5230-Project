from pathlib import Path
from extract_hubert_embeddings import read_words
from gensim.models import Word2Vec
import logging
from config import ROOT, CORPUS_PATH, W2V_PATH



def build_sentences(alignment_path):
    TRAIN_SPLITS = ["train-clean-100", "train-clean-360", "train-other-500"]
    sentences = []

    for split in TRAIN_SPLITS:
        print(f"Reading {split} textgrids")
        for f in sorted((alignment_path / split).rglob("*.TextGrid")):
            w = read_words(f)
            words = [iv.label for iv in w]
            if words:
                sentences.append(words)

    with open(CORPUS_PATH, 'w', encoding="utf8") as output:
        for s in sentences:
            output.write(" ".join(s) + "\n")

    print(f"Output written to: {CORPUS_PATH}")
    print(len(sentences))
    return sentences


def main():
    logging.basicConfig(level=logging.INFO)
    model = Word2Vec(corpus_file=str(CORPUS_PATH), vector_size=300, window=5,
                     negative=5, min_count=5, sg=1, seed=0, workers=1)
    model.wv.save(str(W2V_PATH))

    print(len(model.wv))
    print(model.wv.most_similar("king", topn=5))

if __name__ == '__main__':
    main()