import sounddevice as sd
import numpy as np
import string
import wave
import time

from pathlib import Path
from uuid import uuid4

# givens

samplerate = 16000 # Hz
rectime = 2 # sec
numrec = 10 # recordings per letter

basepath = Path(__file__).resolve().parent
datpath = basepath / 'dataset'

letters = string.ascii_uppercase

# record audio

def recordaudio():

    print('get ready')
    time.sleep(1)
    print('say the letter')

    audio = sd.rec(int(rectime*samplerate),
                   samplerate=samplerate,
                   channels=1,
                   dtype='int16')

    sd.wait()

    return audio.flatten()


# save recording

def saveaudio(audio,filename):

    filename.parent.mkdir(parents=True,exist_ok=True)

    with wave.open(str(filename),'wb') as file:

        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(samplerate)
        file.writeframes(audio.astype(np.int16).tobytes())


def main():

    # loop through all letters and record audio

    for letter in letters:

        letterpath = datpath / letter
        letterpath.mkdir(parents=True,exist_ok=True)

        existing = len(list(letterpath.glob('*.wav')))

        print(f'\nletter: {letter}')
        print(f'existing recordings: {existing}')

        for i in range(numrec):

            response = input(f'recording {i+1}/{numrec}, press enter or q to quit: ')

            if response.lower() == 'q':
                return

            audio = recordaudio()

            # check if recording is too quiet

            if np.max(np.abs(audio.astype(np.int32))) < 100:

                print('recording too quiet, skipping')
                continue

            filename = letterpath / f'{letter}_{uuid4().hex[:12]}.wav'

            saveaudio(audio,filename)

            print(f'saved {filename.name}')

    print('recording completed')


if __name__ == '__main__':

    main()
