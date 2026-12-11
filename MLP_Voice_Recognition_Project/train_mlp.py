from pathlib import Path
import csv, joblib, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from extract_features import LETTERS
BASE = Path('models')

def main():
    X=np.load('processed/X_mfcc.npy'); y=np.load('processed/y_labels.npy')
    if any(np.sum(y==i)<5 for i in range(26)): raise ValueError('Need at least 5 usable recordings per letter; 20 recommended')
    tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    scaler=StandardScaler().fit(X[tr]); a=scaler.transform(X[tr]); b=scaler.transform(X[te])
    model=MLPClassifier(hidden_layer_sizes=(128,64), activation='relu', solver='adam', learning_rate_init=.001, max_iter=500, random_state=42)
    model.fit(a,y[tr]); pred=model.predict(b)
    print('Test accuracy:', accuracy_score(y[te],pred)); print(classification_report(y[te],pred,labels=np.arange(26),target_names=list(LETTERS),zero_division=0))
    BASE.mkdir(exist_ok=True)
    state=dict(model=model,scaler=scaler,X_train=X[tr],y_train=y[tr],X_test=X[te],y_test=y[te],feedback_count=0,seen=[])
    joblib.dump(state,BASE/'voice_letter_mlp.joblib')
    ConfusionMatrixDisplay.from_predictions(y[te],pred,labels=np.arange(26),display_labels=list(LETTERS),xticks_rotation=90)
    plt.tight_layout(); plt.savefig(BASE/'confusion_matrix.png',dpi=180); plt.close()
    with (BASE/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['Index','Actual','Predicted']); w.writerows((i,LETTERS[t],LETTERS[p]) for i,t,p in zip(te,y[te],pred))
    print('Saved baseline model. Running training again resets learned weights; saved feedback audio is retained.')

if __name__=='__main__': main()
