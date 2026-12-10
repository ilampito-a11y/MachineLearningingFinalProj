
import numpy as np
import matplotlib.pyplot as plt
import joblib
import string
import csv

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

# givens

numtrees = 300
testsize = 0.2
seed = 42

basepath = Path(__file__).resolve().parent

processedpath = basepath / 'processed'
modelpath = basepath / 'models'
feedbackpath = basepath / 'feedback'

letters = np.array(list(string.ascii_uppercase))
labels = np.arange(26)


def trainmodel(evaluate=True):

    modelpath.mkdir(exist_ok=True)

    # import dat

    X = np.load(processedpath / 'X_mfcc.npy')
    y = np.load(processedpath / 'y_labels.npy')

    # check dat

    if X.ndim != 2 or X.shape[1] != 52:

        raise ValueError('expected 52 features')

    if y.ndim != 1 or len(X) != len(y):

        raise ValueError('features and labels do not match')

    if not np.all(np.isfinite(X)):

        raise ValueError('invalid feature values')

    for i in labels:

        if np.sum(y == i) < 2:

            raise ValueError(f'not enough recordings for {letters[i]}')

    if set(y) != set(labels):

        raise ValueError('invalid labels')

    # split dat into training and testing

    indices = np.arange(len(y))

    Xtrain,Xtest,ytrain,ytest,trainind,testind = train_test_split(
        X,y,indices,
        test_size=testsize,
        random_state=seed,
        stratify=y
    )

    # import feedback dat

    Xfeedback = []
    yfeedback = []

    for filename in sorted(feedbackpath.glob('*.npz')):

        with np.load(filename) as dat:

            features = dat['features']
            label = int(dat['label'].item())

            if features.shape == (52,) and np.all(np.isfinite(features)) and label in labels:

                Xfeedback.append(features)
                yfeedback.append(label)

    # add feedback dat to training dat

    if len(Xfeedback) > 0:

        Xtrain = np.vstack((Xtrain,Xfeedback))
        ytrain = np.concatenate((ytrain,yfeedback))

    print('training samples:',len(Xtrain))
    print('testing samples:',len(Xtest))
    print('feedback samples:',len(Xfeedback))

    # create random forest model

    model = RandomForestClassifier(
        n_estimators=numtrees,
        criterion='gini',
        max_features='sqrt',
        class_weight='balanced',
        random_state=seed,
        n_jobs=-1
    )

    # train model

    print('training model')

    model.fit(Xtrain,ytrain)

    # save model

    joblib.dump(model,modelpath / 'voice_letter_rf.joblib')

    if evaluate == False:

        return model

    # predict testing dat

    pred = model.predict(Xtest)

    # calculate accuracy

    acc = accuracy_score(ytest,pred)*100

    print(f'model accuracy: {acc:.2f}%')

    # calculate precision recall and f1 score

    report = classification_report(
        ytest,pred,
        labels=labels,
        target_names=letters.tolist(),
        zero_division=0
    )

    print(report)

    with open(modelpath / 'classification_report.txt','w') as file:

        file.write(f'Accuracy: {acc:.2f}%\n\n')
        file.write(report)

    # plot confusion matrix

    fig,ax = plt.subplots(figsize=(12,10))

    ConfusionMatrixDisplay.from_predictions(
        ytest,pred,
        labels=labels,
        display_labels=letters,
        cmap='Blues',
        ax=ax
    )

    plt.title('random forest confusion matrix')
    plt.xlabel('predicted letter')
    plt.ylabel('actual letter')
    plt.tight_layout()

    plt.savefig(modelpath / 'confusion_matrix.png',dpi=300)

    plt.close()

    # calculate feature importance

    importance = model.feature_importances_

    featurenames = []

    for name in ['mfcc mean','mfcc std','delta mean','delta std']:

        for i in range(13):

            featurenames.append(f'{name} {i+1}')

    # sort features by importance

    sortind = np.argsort(importance)[-15:]

    plt.figure(2,figsize=(10,7))

    plt.barh(np.array(featurenames)[sortind],importance[sortind])

    plt.xlabel('feature importance')
    plt.ylabel('mfcc feature')
    plt.title('random forest feature importance')
    plt.tight_layout()

    plt.savefig(modelpath / 'feature_importance.png',dpi=300)

    plt.close()

    # save test dat

    with open(processedpath / 'recording_labels.csv',newline='') as file:

        metadata = list(csv.DictReader(file))

    if len(metadata) != len(y):

        raise ValueError('metadata does not match dat')

    with open(modelpath / 'test_predictions.csv','w',newline='') as file:

        writer = csv.writer(file)

        writer.writerow(['Recording','Actual','Predicted','Correct'])

        for i in range(len(pred)):

            actual = letters[ytest[i]]
            predicted = letters[pred[i]]

            writer.writerow([
                metadata[testind[i]]['Recording'],
                actual,
                predicted,
                int(actual == predicted)
            ])

    return model


if __name__ == '__main__':

    trainmodel()
