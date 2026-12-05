import torch
from transformers import AutoModel, AutoFeatureExtractor
import soundfile as sf
from pathlib import Path
from praatio import textgrid
from tqdm import tqdm
from collections import Counter
import numpy as np
from config import ROOT
from extract_hubert_embeddings import load_soundfile, read_words, word_frames, load_model


def get_whisper_layers(fe, model, data, device):
    inputs = fe(data, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.encoder(**inputs, output_hidden_states=True)

    return torch.stack(outputs.hidden_states)[:, 0]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    MODEL_NAME = "openai/whisper-small"
    DATA = Path(__file__).resolve().parents[1] / "data"
    SPLIT = 'train-clean-100'
    PATH_FLAC = DATA / "librispeech/LibriSpeech" / SPLIT
    PATH_TG = DATA / "alignments" / SPLIT
    OUTPUT = ROOT / 'models' / f"whisper_small_{SPLIT}_embeddings.pt"
    
    flacs = list(PATH_FLAC.rglob("*.flac"))
    fe, model = load_model(MODEL_NAME, device)
    sums = {}
    counts = Counter()
    missing = 0
    skipped = 0

    for flac in tqdm(flacs):
        rel = flac.relative_to(PATH_FLAC)
        tg_path = (PATH_TG / rel).with_suffix(".TextGrid")

        if not tg_path.exists():
            missing += 1
            continue

        words = read_words(tg_path)
        data, _ = load_soundfile(flac)
        layers = get_whisper_layers(fe, model, data, device)
        layers = layers.cpu()
        n_frames = min(len(data) // 320, layers.shape[1])

        for w in words:
            start, end, label = w[0], w[1], w[2]
            if end > 30:
                skipped += 1
                continue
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
    print(f"Skipped words: {skipped}")

    torch.save({"sums": sums, "counts": counts}, OUTPUT)
            
    return

if __name__ == '__main__':
    main()