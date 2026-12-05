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


# def load_model(data, model_name):
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     # feature extractor
#     fe = AutoFeatureExtractor.from_pretrained(model_name)
#     inputs = fe(data, sampling_rate=16000, return_tensors='pt')
#     inputs = inputs.to(device)

#     # load model
#     model = AutoModel.from_pretrained(model_name).to(device)
    
#     # eval
#     model.eval()
#     with torch.no_grad():
#       outputs = model(**inputs, output_hidden_states=True)

#     return outputs.hidden_states

def load_hubert(model_name, device):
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
    MODEL_NAME = "facebook/hubert-base-ls960"
    DATA = Path(__file__).resolve().parents[1] / "data"
    # flac_path = DATA / "librispeech/LibriSpeech/dev-clean/1272/128104/1272-128104-0000.flac"
    # TEXT_GRID_PATH = DATA / "alignments/dev-clean/1272/128104/1272-128104-0000.TextGrid"
    DEV_PATH_FLAC = DATA / "librispeech/LibriSpeech/dev-clean"
    DEV_PATH_TG = DATA / "alignments/dev-clean"


    flacs = list(DEV_PATH_FLAC.rglob("*.flac"))
    assert len(flacs) == 2703

    fe, model = load_hubert(MODEL_NAME, device)


    sums = {}
    counts = Counter()
    for flac in tqdm(flacs):
        rel = flac.relative_to(DEV_PATH_FLAC)
        tg_path = (DEV_PATH_TG / rel).with_suffix(".TextGrid")

        if not tg_path.exists():
            continue

        words = read_words(tg_path)
        data, _ = load_soundfile(flac)
        layers = get_layers(fe, model, data, device)
        n_frames = layers.shape[1]

        for w in words:
            start, end, label = w[0], w[1], w[2]
            lo, hi = word_frames(start, end, n_frames)
            vec = layers[:, lo:hi].mean(dim=1)

            if label not in sums:
                sums[label] = np.zeros((13,768))

            sums[label] += vec.cpu().numpy()
            counts[label] +=1

    print(len(counts))
    print(counts.most_common(10))
    print(any(np.isnan(v).any() for v in sums.values()))
           
    return

if __name__ == '__main__':
    main()