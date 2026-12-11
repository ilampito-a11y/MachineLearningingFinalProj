import csv, string
from pathlib import Path
import librosa
import numpy as np
SR = 16000
LETTERS = string.ascii_uppercase

def features(audio):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not audio.size or np.max(np.abs(audio)) < .005:
        raise ValueError('Audio too quiet')
    audio, _ = librosa.effects.trim(audio, top_db=30)
    if len(audio) < .08*SR: raise ValueError('Audio too short')
    m = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=13, n_fft=512, hop_length=160)
    d = librosa.feature.delta(m, width=5, mode='nearest') if m.shape[1]>=5 else np.zeros_like(m)
    x = np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)
    if not np.isfinite(x).all(): raise ValueError('Invalid features')
    return x

def from_file(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    return features(audio)

def main():
    X, y, rows = [], [], []
    for i, letter in enumerate(LETTERS):
        for p in sorted((Path('dataset')/letter).glob('*.wav')):
            try: x = from_file(p)
            except Exception as e: print('Skipped', p, e); continue
            X.append(x); y.append(i); rows.append([str(p),letter,i])
        print(letter, y.count(i))
    if not X: raise RuntimeError('Record audio first')
    out = Path('processed'); out.mkdir(exist_ok=True)
    np.save(out/'X_mfcc.npy', np.asarray(X)); np.save(out/'y_labels.npy', np.asarray(y)); np.save(out/'label_names.npy', np.array(list(LETTERS)))
    with (out/'recording_labels.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['Recording','Letter','Numerical_Label']); w.writerows(rows)
    print('Feature shape:', np.shape(X))

if __name__ == '__main__': main()
