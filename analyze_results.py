
import numpy as np
import matplotlib.pyplot as plt
import string
import csv

from pathlib import Path

from sklearn.metrics import ConfusionMatrixDisplay

# givens

basepath = Path(__file__).resolve().parent

logpath = basepath / 'feedback' / 'prediction_log.csv'
resultpath = basepath / 'results'

resultpath.mkdir(exist_ok=True)

letters = list(string.ascii_uppercase)

# import dat

if not logpath.exists():

    raise SystemExit('no prediction dat found')

with open(logpath,newline='') as file:

    dat = list(csv.DictReader(file))

if len(dat) == 0:

    raise SystemExit('no prediction dat found')

correct = np.array([int(row['Correct']) for row in dat])

reward = np.array([int(row['Reward']) for row in dat])

actual = np.array([row['Actual'] for row in dat])

pred = np.array([row['Predicted'] for row in dat])

confidence = np.array([float(row['Confidence_Percent']) for row in dat])

# calculate total correct and incorrect predictions

total = len(correct)

numcorrect = np.sum(correct)

numincorrect = total-numcorrect

acc = numcorrect/total*100

# calculate cumulative accuracy and reward

trials = np.arange(1,total+1)

cumacc = np.cumsum(correct)/trials*100

cumreward = np.cumsum(reward)

# plot accuracy as a function of number of predictions

plt.figure(1)

plt.plot(trials,cumacc)

plt.xlabel('number of predictions')
plt.ylabel('accuracy (%)')
plt.title('random forest accuracy')
plt.ylim(0,100)
plt.grid(True)
plt.tight_layout()

plt.savefig(resultpath / 'live_accuracy.png',dpi=300)

# plot cumulative reward

plt.figure(2)

plt.plot(trials,cumreward)

plt.xlabel('number of predictions')
plt.ylabel('cumulative reward')
plt.title('random forest reward')
plt.grid(True)
plt.tight_layout()

plt.savefig(resultpath / 'cumulative_reward.png',dpi=300)

# calculate accuracy for each letter

letteracc = []

for i in range(len(letters)):

    mask = actual == letters[i]

    if np.sum(mask) > 0:

        letteracc.append(np.mean(pred[mask] == letters[i])*100)

    else:

        letteracc.append(np.nan)

# plot accuracy for each letter

plt.figure(3,figsize=(10,5))

plt.bar(letters,letteracc)

plt.xlabel('letter')
plt.ylabel('accuracy (%)')
plt.title('accuracy per letter')
plt.ylim(0,100)
plt.grid(axis='y')
plt.tight_layout()

plt.savefig(resultpath / 'letter_accuracy.png',dpi=300)

# plot confusion matrix

fig,ax = plt.subplots(figsize=(12,10))

ConfusionMatrixDisplay.from_predictions(
    actual,pred,
    labels=letters,
    display_labels=letters,
    cmap='Blues',
    ax=ax
)

plt.xlabel('predicted letter')
plt.ylabel('actual letter')
plt.title('live prediction confusion matrix')
plt.tight_layout()

plt.savefig(resultpath / 'live_confusion_matrix.png',dpi=300)

# plot confidence for each prediction

plt.figure(5)

plt.plot(trials,confidence)

plt.xlabel('number of predictions')
plt.ylabel('confidence (%)')
plt.title('model confidence')
plt.ylim(0,100)
plt.grid(True)
plt.tight_layout()

plt.savefig(resultpath / 'confidence.png',dpi=300)

# display final results

print('total predictions:',total)
print('correct predictions:',numcorrect)
print('incorrect predictions:',numincorrect)
print(f'overall accuracy: {acc:.2f}%')
print(f'average confidence: {np.mean(confidence):.2f}%')
print('total reward:',np.sum(reward))

plt.show()
