
import librosa
import numpy as np
import string
import csv

from pathlib import Path

# givens

samplerate = 16000 # Hz
nmfcc = 13
nfft = 512
hoplength = 160

basepath = Path(__file__).resolve().parent

datpath = basepath / 'dataset'
processedpath = basepath / 'processed'

letters = string.ascii_uppercase

# extract mfcc features from audio

def extractmfcc(filename):

    audio,sr = librosa.load(filename,sr=samplerate,mono=True)

    # check for empty recordings

    if audio.size == 0 or np.max(np.abs(audio)) < 1e-4:

        raise ValueError('empty or silent recording')

    # remove silence from recording

    audio,_ = librosa.effects.trim(audio,top_db=30)

    if len(audio) < 0.08*samplerate:

        raise ValueError('recording too short')

    # calculate mfcc

    mfcc = librosa.feature.mfcc(y=audio,
                                sr=sr,
                                n_mfcc=nmfcc,
                                n_fft=nfft,
                                hop_length=hoplength)

    # calculate change in mfcc

    if mfcc.shape[1] >= 5:

        delta = librosa.feature.delta(mfcc,width=5,mode='nearest')

    else:

        delta = np.zeros_like(mfcc)

    # calculate mean and std of mfcc and delta

    mfccmean = np.mean(mfcc,axis=1)
    mfccstd = np.std(mfcc,axis=1)

    deltamean = np.mean(delta,axis=1)
    deltastd = np.std(delta,axis=1)

    # combine all 52 features

    features = np.concatenate([mfccmean,mfccstd,deltamean,deltastd])

    return features.astype(np.float32)


def main():

    X = []
    y = []
    fileinfo = []

    processedpath.mkdir(exist_ok=True)

    # loop through each letter

    for label,letter in enumerate(letters):

        letterpath = datpath / letter

        recordings = sorted(letterpath.glob('*.wav'))

        print(f'processing letter {letter}')

        # loop through recordings for each letter

        for recording in recordings:

            try:

                features = extractmfcc(recording)

                X.append(features)
                y.append(label)

                fileinfo.append([recording.name,letter,label])

            except Exception as error:

                print(f'skipping {recording.name}: {error}')

    if len(X) == 0:

        raise ValueError('no valid recordings found')

    # convert dat into arrays

    X = np.array(X,dtype=np.float32)
    y = np.array(y,dtype=np.int64)

    # save dat

    np.save(processedpath / 'X_mfcc.npy',X)
    np.save(processedpath / 'y_labels.npy',y)
    np.save(processedpath / 'label_names.npy',np.array(list(letters)))

    with open(processedpath / 'recording_labels.csv','w',newline='') as file:

        writer = csv.writer(file)

        writer.writerow(['Recording','Letter','Numerical_Label'])

        writer.writerows(fileinfo)

    # display dat

    print('\nfeature extraction completed')
    print('feature matrix:',X.shape)
    print('label matrix:',y.shape)

    for i in range(len(letters)):

        print(f'{letters[i]}: {np.sum(y == i)} recordings')


if __name__ == '__main__':

    main()
