from pathlib import Path
MIN_COUNT = 5
VOCAB_SOURCES = ["hubert", "cmu", "glove", "w2v"]
TAG = f"mc{MIN_COUNT}_" + "-".join(VOCAB_SOURCES)
ROOT = Path(__file__).resolve().parents[1]
EMBED_PATH = ROOT / "models" / "hubert_train_embeddings.pt"
WHISPER_EMBED_PATH = ROOT / "models" / "whisper_small_train-clean-100_embeddings.pt"
W2V_PATH = ROOT / "models" / "w2v_librispeech960.kv"
CORPUS_PATH = ROOT / "data" / "w2v_corpus_960h.txt"