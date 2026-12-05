import torch
from transformers import AutoModel, AutoFeatureExtractor
import soundfile as sf
from pathlib import Path
from praatio import textgrid
from tqdm import tqdm
from collections import Counter
import numpy as np

def load_soundfile(path):
    data, samplerate = sf.read(path)

    return data, samplerate


def load_model(model_name, device):
    fe = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return fe, model


def get_layers(fe, model, data, device):
    inputs = fe(data, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    return torch.stack(outputs.hidden_states)[:, 0]


def read_words(text_grid_path):

    tg = textgrid.openTextgrid(text_grid_path, includeEmptyIntervals=False)
    words = tg.getTier("words")
    words = [w for w in words if w.label != "<unk>"]

    return words


def word_frames(start, end, n_frames):
    lo = round(start * 50)
    hi = round(end * 50)

    if lo >= n_frames:
        lo = n_frames - 1
    if hi <= lo:
        hi = lo + 1
    if hi > n_frames:
        hi = n_frames
    
    return lo, hi

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    MODEL_NAME = "facebook/hubert-base-ls960"
    DATA = Path(__file__).resolve().parents[1] / "data"
    TRAIN_PATH_FLAC = DATA / "librispeech/LibriSpeech/train-clean-100"
    TRAIN_PATH_TG = DATA / "alignments/train-clean-100"


    flacs = list(TRAIN_PATH_FLAC.rglob("*.flac"))

    fe, model = load_model(MODEL_NAME, device)

    sums = {}
    counts = Counter()
    missing = 0
    for flac in tqdm(flacs):
        rel = flac.relative_to(TRAIN_PATH_FLAC)
        tg_path = (TRAIN_PATH_TG / rel).with_suffix(".TextGrid")

        if not tg_path.exists():
            missing += 1
            continue

        words = read_words(tg_path)
        data, _ = load_soundfile(flac)
        layers = get_layers(fe, model, data, device)
        layers = layers.cpu()
        n_frames = layers.shape[1]

        for w in words:
            start, end, label = w[0], w[1], w[2]
            lo, hi = word_frames(start, end, n_frames)
            vec = layers[:, lo:hi].mean(dim=1)

            if label not in sums:
                sums[label] = np.zeros((13,768))

            sums[label] += vec.numpy()
            counts[label] +=1

    print(f"Number of unique words: {len(counts)}")
    print(f"10 most common words: {counts.most_common(10)}")
    print(f"Missing values in sums: {any(np.isnan(v).any() for v in sums.values())}")
    print(f"Missing text grid files: {missing}")

    torch.save({"sums": sums, "counts": counts}, "hubert_train_embeddings.pt")
            
    return

if __name__ == '__main__':
    main()