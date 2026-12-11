"""Run 130 guided, human-verified MLP feedback trials using the existing model."""
import csv
import os
from pathlib import Path
from datetime import datetime
import shutil
import joblib
import numpy as np
from sklearn.metrics import accuracy_score

os.chdir(Path(__file__).resolve().parent)
from record_audio import record, save
from extract_features import features, LETTERS
from voice_recognition_mlp import PATH, update

N = 5
LOG = Path('models/structured_feedback_results.csv')
SUMMARY = Path('models/structured_feedback_summary.csv')
BACKUP = Path('models/voice_letter_mlp_before_structured.joblib')
FIELDS = ['Trial','Target','Attempt','Prediction','Actual','Correct','Reward','Cumulative_reward','Live_accuracy_percent','Held_out_before_percent','Held_out_after_percent','Feedback_count','Recording','Timestamp']

def held(state):
    return 100 * accuracy_score(state['y_test'], state['model'].predict(state['scaler'].transform(state['X_test'])))

def write_summary(rows):
    with SUMMARY.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Letter','Completed','Correct','Incorrect','Accuracy_percent','Reward'])
        for letter in [*LETTERS, 'TOTAL']:
            subset = [r for r in rows if letter == 'TOTAL' or r['Target'] == letter]
            c = sum(int(r['Correct']) for r in subset)
            w.writerow([letter,len(subset),c,len(subset)-c,round(100*c/len(subset),2) if subset else '',2*c-len(subset)])

def main():
    if not PATH.exists():
        raise SystemExit('Existing MLP model not found. Put this script in your trained MLP project folder.')
    state = joblib.load(PATH)
    rows = []
    if LOG.exists():
        with LOG.open(newline='') as f: rows = list(csv.DictReader(f))
    if not BACKUP.exists(): shutil.copy2(PATH, BACKUP)
    # Recover feedback already saved by the original program.
    for i, letter in enumerate(LETTERS):
        for p in sorted((Path('feedback_dataset')/letter).glob('*.wav')):
            update(state,p,i)
    schedule = [(letter, attempt) for letter in LETTERS for attempt in range(1,N+1)]
    for i,r in enumerate(rows):
        if i >= len(schedule) or (r['Target'],int(r['Attempt'])) != schedule[i] or r['Recording'] not in state['seen']:
            raise SystemExit('Results and model do not match. Keep your files and check before continuing.')
    correct = sum(int(r['Correct']) for r in rows)
    write_summary(rows)
    print(f'Guided feedback: {len(rows)}/{len(schedule)} completed. Held-out accuracy: {held(state):.2f}%')
    for i in range(len(rows),len(schedule)):
        letter, attempt = schedule[i]
        while True:
            cmd = input(f'\nTrial {i+1}/130 | Say {letter} | Attempt {attempt}/5 | ENTER to record, Q to quit: ').strip().upper()
            if cmd == 'Q': return
            if cmd: continue
            audio = record()
            try: x = features(audio.astype(np.float32)/32768)
            except ValueError as e: print(e); continue
            pred = int(state['model'].predict(state['scaler'].transform(x[None,:]))[0])
            predicted = LETTERS[pred]
            print(f'Predicted: {predicted} | Requested: {letter}')
            answer = input('Did you clearly say the requested letter? Y (verify and learn), R (retry), Q (quit): ').strip().upper()
            if answer == 'Q': return
            if answer != 'Y': continue
            label = LETTERS.index(letter)
            before = held(state)
            timestamp = datetime.now()
            path = Path('feedback_dataset')/letter/('guided_'+timestamp.strftime('%Y%m%d_%H%M%S_%f')+'.wav')
            save(path,audio)
            update(state,path,label)
            after = held(state)
            hit = int(pred == label); correct += hit
            row = dict(zip(FIELDS,[i+1,letter,attempt,predicted,letter,hit,2*hit-1,2*correct-(i+1),round(100*correct/(i+1),4),round(before,4),round(after,4),state['feedback_count'],str(path),timestamp.isoformat()]))
            with LOG.open('a',newline='') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS)
                if f.tell()==0: w.writeheader()
                w.writerow(row)
            rows.append(row); write_summary(rows)
            print(f'{"Correct" if hit else "Incorrect"} | Reward: {2*hit-1:+d} | Live accuracy: {100*correct/(i+1):.2f}% | Held-out: {before:.2f}% -> {after:.2f}%')
            break
    print(f'\nCompleted 130 trials. Correct: {correct}/130 ({100*correct/130:.2f}%). Reward: {2*correct-130:+d}.')
    print('Results:', LOG, '| Summary:', SUMMARY)

if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped. Completed logged trials are saved.')
