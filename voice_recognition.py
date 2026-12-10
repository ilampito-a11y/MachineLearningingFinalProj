
import numpy as np
import joblib
import string
import csv
import tempfile

from pathlib import Path
from datetime import datetime
from uuid import uuid4

from record_audio import recordaudio,saveaudio
from extract_features import extractmfcc
from train_model import trainmodel

# givens

basepath = Path(__file__).resolve().parent

modelpath = basepath / 'models' / 'voice_letter_rf.joblib'
feedbackpath = basepath / 'feedback'
recordingpath = feedbackpath / 'recordings'
logpath = feedbackpath / 'prediction_log.csv'

letters = string.ascii_uppercase

autoretrain = True

feedbackpath.mkdir(exist_ok=True)

# save feedback dat

def savefeedback(audio,features,pred,actual,confidence,correct):

    recid = uuid4().hex[:12]

    label = letters.index(actual)

    # save raw audio

    filename = recordingpath / actual / f'{actual}_{recid}.wav'

    saveaudio(audio,filename)

    # save features and actual label

    np.savez(
        feedbackpath / f'{actual}_{recid}.npz',
        features=features.flatten(),
        label=label
    )

    # assign reward based on prediction

    if correct:

        reward = 1

    else:

        reward = -1

    # save prediction dat to csv

    newfile = not logpath.exists()

    with open(logpath,'a',newline='') as file:

        writer = csv.writer(file)

        if newfile:

            writer.writerow([
                'Date',
                'Recording_ID',
                'Predicted',
                'Actual',
                'Confidence_Percent',
                'Correct',
                'Reward'
            ])

        writer.writerow([
            datetime.now().isoformat(timespec='seconds'),
            recid,
            pred,
            actual,
            round(confidence*100,2),
            int(correct),
            reward
        ])


# calculate live accuracy and total reward

def calcstats():

    if not logpath.exists():

        return

    with open(logpath,newline='') as file:

        dat = list(csv.DictReader(file))

    if len(dat) == 0:

        return

    total = len(dat)

    correct = sum(int(row['Correct']) for row in dat)

    incorrect = total-correct

    reward = sum(int(row['Reward']) for row in dat)

    acc = correct/total*100

    print('\ntotal predictions:',total)
    print('correct predictions:',correct)
    print('incorrect predictions:',incorrect)
    print(f'live accuracy: {acc:.2f}%')
    print('total reward:',reward)


def main():

    # import model

    if not modelpath.exists():

        print('run train_model.py first')
        return

    model = joblib.load(modelpath)

    print('random forest voice recognition')

    calcstats()

    # loop through predictions

    while True:

        response = input('\npress enter to record or q to quit: ').lower()

        if response == 'q':

            break

        # record audio

        audio = recordaudio()

        # calculate mfcc features

        try:

            with tempfile.TemporaryDirectory() as folder:

                filename = Path(folder) / 'audio.wav'

                saveaudio(audio,filename)

                features = extractmfcc(filename)

        except ValueError as error:

            print(error)
            continue

        X = features.reshape(1,-1)

        # predict letter

        prednum = int(model.predict(X)[0])

        pred = letters[prednum]

        prob = model.predict_proba(X)[0]

        confidence = np.max(prob)

        # display prediction

        print('\npredicted letter:',pred)
        print('numerical value:',prednum)
        print(f'confidence: {confidence*100:.2f}%')

        # check if prediction is correct

        response = input('was prediction correct? y/n/s: ').lower().strip()

        while response not in ['y','n','s']:

            response = input('enter y, n or s: ').lower().strip()

        if response == 's':

            continue

        elif response == 'y':

            actual = pred

        else:

            actual = input('what letter did you say? ').upper().strip()

            while len(actual) != 1 or actual not in letters:

                actual = input('enter a letter a-z: ').upper().strip()

        correct = pred == actual

        # reward system

        if correct:

            print('correct, reward +1')

        else:

            print('incorrect, reward -1')

        # save feedback dat

        savefeedback(
            audio,
            features,
            pred,
            actual,
            confidence,
            correct
        )

        # retrain model with feedback

        if autoretrain:

            model = trainmodel(evaluate=False)

            print('model updated')

        # display performance dat

        calcstats()

    print('voice recognition ended')


if __name__ == '__main__':

    main()
