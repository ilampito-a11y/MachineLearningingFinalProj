import string, time, wave
from pathlib import Path
import numpy as np
import sounddevice as sd
SR = 16000
SAMPLES_PER_LETTER = 10

def record():
    print('Get ready...', flush=True)
    time.sleep(1)
    print('Speak now!', flush=True)
    audio = sd.rec(2*SR, samplerate=SR, channels=1, dtype='int16')
    sd.wait()
    return audio.reshape(-1)

def save(path, audio):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, SR, 0, 'NONE', 'not compressed'))
        f.writeframes(np.asarray(audio, dtype='<i2').tobytes())

def main():
    for letter in string.ascii_uppercase:
        folder = Path('dataset') / letter
        folder.mkdir(parents=True, exist_ok=True)
        while len(list(folder.glob('*.wav'))) < SAMPLES_PER_LETTER:
            count = len(list(folder.glob('*.wav')))
            if input(f'{letter}: {count}/{SAMPLES_PER_LETTER}. ENTER to record, Q to quit: ').strip().upper() == 'Q':
                return
            audio = record()
            peak = np.max(np.abs(audio.astype(float))) / 32768
            if peak < .005:
                print('Too quiet; try again.'); continue
            i = 1
            while (folder / f'{letter}_{i:03}.wav').exists(): i += 1
            save(folder / f'{letter}_{i:03}.wav', audio)
            print('Saved. Peak:', round(peak, 3))
    print('Dataset complete.')

if __name__ == '__main__':
    main()
