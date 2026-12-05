# Do Speech Transformers Learn What Words Mean?

Code for a CSCI 5230 term project that evaluates semantic word representations in two frozen speech encoders, HuBERT Base and the Whisper Small encoder. One vector per word is taken from every layer and compared with human word similarity ratings on 13 benchmarks.

## Method in brief

1. Each LibriSpeech utterance is passed through the encoder once, and all 13 hidden layers are kept.
2. Word start and end times from forced alignments select the frames for each word. The frames are averaged, and the result is averaged again over every occurrence of the word.
3. Words heard at least 5 times are kept (11,677 words for HuBERT).
4. Vectors are left raw, centered, or standardized per dimension before cosine similarity is computed for each benchmark pair.
5. Agreement with human ratings is measured with Spearman correlation, reported as ρ × 100.
6. Scores are compared with a random baseline, a phonetic baseline (CMUdict edit distance), word2vec trained on the 960 hour LibriSpeech transcripts, and GloVe.
7. A paired bootstrap with 10,000 resamples gives 95% confidence intervals and tests the Whisper minus HuBERT difference.

## Repository layout

```
src/
  config.py                      shared paths and settings
  extract_hubert_embeddings.py   HuBERT word vectors (sums and counts per layer)
  extract_whisper_embeddings.py  Whisper encoder word vectors
  hubert_test.py                 quick extraction check on dev-clean
  train_word2vec.py              word2vec on the 960 hour transcripts
  build_valid_pairs.py           one shared pair file per benchmark
  evaluate.py                    cosine similarities and ρ for every layer and normalization
  baselines.py                   word2vec, GloVe and random baselines
  phonetic_control.py            sound only baseline from CMUdict
  bootstrap.py                   confidence intervals and paired tests
  plot_layer_curves.py           ρ by layer figure
  transformer_embeddings.ipynb   early exploration (normalization study, nearest neighbors)
data/
  benchmarks/                    word similarity benchmarks
  valid_pairs/                   pairs covered by every system, one file per benchmark
outputs/
  results_*.csv                  ρ for every system, layer and normalization
  sims/                          similarity of every pair for every system
  bootstrap_v1.csv               bootstrap intervals and p values
```

Model weights, embeddings and raw audio are not included because of their size. The steps below rebuild them.

## Setup

Python 3.10 or newer is recommended.

```
pip install torch transformers soundfile praatio tqdm numpy pandas scipy gensim nltk python-Levenshtein matplotlib
python -c "import nltk; nltk.download('cmudict')"
```

A GPU is strongly recommended for extraction. HuBERT and Whisper weights download automatically from Hugging Face, and GloVe downloads through `gensim` the first time it is used.

## Data

1. LibriSpeech from https://www.openslr.org/12, unpacked to `data/librispeech/LibriSpeech/` (train-clean-100 for extraction, dev-clean for the quick test, and all training splits for the word2vec corpus).
2. Montreal Forced Aligner alignments from https://zenodo.org/records/2619474, unpacked to `data/alignments/` with one folder per split.

## Running the pipeline

Run the scripts from `src/` in this order.

```
cd src
python extract_hubert_embeddings.py
python extract_whisper_embeddings.py
python train_word2vec.py
python build_valid_pairs.py
python evaluate.py
python baselines.py
python phonetic_control.py
python bootstrap.py
python plot_layer_curves.py
```

`extract_hubert_embeddings.py` writes `hubert_train_embeddings.pt` to the working directory, so move it into `models/` before evaluation. Every other script reads and writes the paths set in `config.py`. The extraction steps take several hours each and produce files of 3 to 4 GB. The figure is saved to `report/NLP_Project/figures/`.

## Main results

ρ × 100 on MEN (1,851 pairs), using the layer and normalization chosen on MTurk-771. Brackets give 95% bootstrap intervals.

| System | MEN |
|---|---|
| Phonetic baseline | 5.8 |
| HuBERT, layer 9, standardized | 28.2 [23.8, 32.5] |
| Whisper encoder, layer 12, standardized | 30.7 [26.4, 34.8] |
| word2vec (same transcripts) | 63.5 |
| GloVe 6B 300d | 72.3 |

Both speech models score well above chance and above the sound only baseline but reach less than half of what a text model learns from the same words. Standardizing each dimension is necessary, since raw cosine on HuBERT gives scores at or below zero.
