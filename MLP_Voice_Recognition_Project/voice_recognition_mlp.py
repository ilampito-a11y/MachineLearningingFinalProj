import csv, joblib, numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.metrics import accuracy_score
from record_audio import record, save
from extract_features import features, from_file, LETTERS
PATH=Path('models/voice_letter_mlp.joblib')

def update(state, path, label):
    key=str(path)
    if key in state['seen']: return
    x=from_file(path)
    # Replay original training examples, never held-out test examples.
    rng=np.random.default_rng(42+state['feedback_count'])
    X,y=state['X_train'],state['y_train']
    ids=np.concatenate([rng.choice(np.flatnonzero(y==i),size=2,replace=True) for i in range(26)])
    batch=np.vstack([X[ids],np.repeat(x[None,:],8,axis=0)])
    labels=np.concatenate([y[ids],np.full(8,label)])
    state['model'].partial_fit(state['scaler'].transform(batch),labels)
    state['feedback_count']+=1; state['seen'].append(key)
    temp=PATH.with_suffix('.tmp'); joblib.dump(state,temp); temp.replace(PATH)

def main():
    if not PATH.exists(): raise RuntimeError('Run train_mlp.py first')
    state=joblib.load(PATH); model=state['model']; scaler=state['scaler']
    # Recover saved feedback not yet applied, including after a baseline reset.
    for i,l in enumerate(LETTERS):
        for p in sorted((Path('feedback_dataset')/l).glob('*.wav')): update(state,p,i)
    correct=total=reward=0
    print('Feedback examples learned:',state['feedback_count'])
    while input('ENTER to record, Q to quit: ').strip().upper()!='Q':
        audio=record()
        try: x=features(audio.astype(np.float32)/32768)
        except ValueError as e: print(e); continue
        pred=int(model.predict(scaler.transform(x[None,:]))[0]); print('Prediction:',LETTERS[pred], '| numeric label:',pred)
        answer=input('Correct? Y / N / S (skip): ').strip().upper()
        if answer=='Y': label=pred
        elif answer=='N':
            actual=input('Actual letter: ').strip().upper()
            if len(actual)!=1 or actual not in LETTERS: print('Invalid letter'); continue
            label=LETTERS.index(actual)
        else: continue
        path=Path('feedback_dataset')/LETTERS[label]/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.wav')
        save(path,audio); update(state,path,label)
        total+=1; correct+=int(pred==label); reward+=1 if pred==label else -1
        acc=accuracy_score(state['y_test'],model.predict(scaler.transform(state['X_test'])))
        log=Path('models/feedback_log.csv'); new=not log.exists()
        with log.open('a',newline='') as f:
            w=csv.writer(f)
            if new: w.writerow(['Timestamp','Prediction','Actual','Reward','Total_feedback','Held_out_accuracy'])
            w.writerow([datetime.now().isoformat(),LETTERS[pred],LETTERS[label],1 if pred==label else -1,state['feedback_count'],acc])
        print(f'Updated weights | Session reward: {reward:+d} | Live accuracy: {correct/total:.1%} | Held-out accuracy: {acc:.1%}')

if __name__=='__main__': main()
