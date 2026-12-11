"""Read-only analysis of completed MLP experiment; no training or microphone use."""
import csv, string, zipfile, io
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
import joblib
B=Path(__file__).resolve().parent; O=B/'comparison_results'; O.mkdir(exist_ok=True)
L=list(string.ascii_uppercase)
def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def arrays(rows):
    a=np.array([r['Actual'] for r in rows]); p=np.array([r.get('Predicted',r.get('Prediction')) for r in rows]); return a,p

def metrics(rows):
    a,p=arrays(rows); c=(a==p).astype(int); t=np.arange(1,len(c)+1); return t,100*np.cumsum(c)/t,np.cumsum(2*c-1),[100*np.mean(p[a==l]==l) if np.any(a==l) else np.nan for l in L]
def save(name):
    plt.tight_layout(); plt.savefig(O/(name+'.png'),dpi=300); plt.close()
def matrix(rows,name,title):
    a,p=arrays(rows); fig,ax=plt.subplots(figsize=(12,10)); ConfusionMatrixDisplay.from_predictions(a,p,labels=L,display_labels=L,cmap='Blues',ax=ax); ax.set(title=title,xlabel='predicted letter',ylabel='actual letter'); save(name)
def report(rows,name):
    a,p=arrays(rows); (O/(name+'.txt')).write_text(f'Accuracy: {100*np.mean(a==p):.2f}%\n\n'+classification_report(a,p,labels=L,zero_division=0))
def main():
    live=read(B/'models/structured_feedback_results.csv'); initial=read(B/'models/test_predictions.csv'); rf=read(B/'rf_live_reference.csv'); ri=read(B/'rf_initial_reference.csv')
    if not live or not initial: raise SystemExit('Missing completed MLP results.')
    for name,rows in [('mlp_initial',initial),('mlp_live',live),('rf_initial',ri),('rf_live',rf)]:
        matrix(rows,name+'_confusion_matrix',name.replace('_',' ').upper()+' confusion matrix'); report(rows,name+'_classification_report')
    m=metrics(live); r=metrics(rf)
    for i,name,ylabel in [(1,'live_accuracy','accuracy (%)'),(2,'cumulative_reward','cumulative reward')]:
        for comparison in [False,True]:
            plt.figure(); plt.plot(m[0],m[i],label='MLP');
            if comparison: plt.plot(r[0],r[i],label='Random Forest'); plt.legend()
            plt.xlabel('number of predictions'); plt.ylabel(ylabel); plt.title(name.replace('_',' ')); plt.grid(True)
            if i==1: plt.ylim(0,100)
            save(('comparison_' if comparison else 'mlp_')+name)
    x=np.arange(26)
    for comparison in [False,True]:
        plt.figure(figsize=(10,5)); plt.bar(x-.2 if comparison else x,m[3],width=.4 if comparison else .8,label='MLP')
        if comparison: plt.bar(x+.2,r[3],width=.4,label='Random Forest'); plt.legend()
        plt.xticks(x,L); plt.xlabel('letter'); plt.ylabel('accuracy (%)'); plt.ylim(0,100); plt.grid(axis='y'); save(('comparison_' if comparison else 'mlp_')+'letter_accuracy')
    plt.figure(); plt.plot(m[0],[float(v['Held_out_after_percent']) for v in live],label='MLP held-out accuracy'); plt.axhline(float(live[0]['Held_out_before_percent']),linestyle='--',label='Before structured feedback'); plt.ylim(0,100); plt.xlabel('trial'); plt.ylabel('accuracy (%)'); plt.legend(); plt.grid(); save('mlp_held_out_accuracy')
    notes=['MLP historical confidence was not logged; cannot reconstruct it from final model.']
    backup=B/'models/voice_letter_mlp_before_structured.joblib'
    if backup.exists():
        try:
            s=joblib.load(backup); X=s['scaler'].transform(s['X_test']); y=s['y_test']; imp=permutation_importance(s['model'],X,y,n_repeats=20,random_state=42,scoring='accuracy'); names=[f'{g} {i+1}' for g in ['mfcc mean','mfcc std','delta mean','delta std'] for i in range(13)]; idx=np.argsort(imp.importances_mean)[-15:]; plt.figure(figsize=(10,7)); plt.barh(np.array(names)[idx],imp.importances_mean[idx],xerr=imp.importances_std[idx]); plt.xlabel('accuracy decrease after permutation'); plt.title('MLP permutation importance (pre-structured model)'); save('mlp_feature_importance'); notes.append('Permutation importance uses pre-structured checkpoint, which may include earlier feedback; not equivalent to RF impurity importance.')
        except Exception as e: notes.append('Feature importance unavailable: '+str(e))
    else: notes.append('Pre-structured model backup missing; feature importance skipped.')
    with (O/'comparison_summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['Model','Phase','Trials','Correct','Incorrect','Accuracy_percent','Reward']);
        for model,phase,rows in [('MLP','initial',initial),('Random Forest','initial',ri),('MLP','live',live),('Random Forest','live',rf)]:
            a,p=arrays(rows); c=int(sum(a==p)); n=len(a); w.writerow([model,phase,n,c,n-c,100*c/n,2*c-n if phase=='live' else ''])
    (O/'limitations.txt').write_text('\n'.join(notes+['Live predictions are pre-update; initial test and live accuracy measure different things. Different speakers/recordings limit causal comparisons.']))
    print('Saved results to',O)
if __name__=='__main__': main()
