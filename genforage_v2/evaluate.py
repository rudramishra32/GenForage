"""Nested validation: model/settings and threshold selected only inside outer training folds."""
import itertools
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
                             f1_score, accuracy_score, confusion_matrix, brier_score_loss)
from .model import FEATURE_SETS, features, pipeline, TARGET

# Fixed, compact search. Multiple settings of Logistic Regression, never a second algorithm.
C_VALUES = (.01, .1, 1.0, 10.0)
WEIGHTS = (None, 'balanced')
MIN_PRECISION, MIN_RECALL = .30, .70
SEEDS = (42, 1729, 2027)


def metrics(y, scores, predicted):
    y, scores, predicted = map(np.asarray, (y, scores, predicted))
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(n=len(y), positives=int(y.sum()), precision=float(precision_score(y,predicted,zero_division=0)),
                recall=float(recall_score(y,predicted,zero_division=0)), f1=float(f1_score(y,predicted,zero_division=0)),
                accuracy=float(accuracy_score(y,predicted)), roc_auc=float(roc_auc_score(y,scores)),
                average_precision=float(average_precision_score(y,scores)), brier=float(brier_score_loss(y,scores)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),flag_rate=float(predicted.mean()))


def choose_threshold(y, scores):
    # Only inner out-of-fold scores; candidates include all-positive and all-negative.
    y, scores = np.asarray(y), np.asarray(scores)
    rows=[]
    for t in np.r_[0., np.unique(scores), np.nextafter(1., 2.)]:
        pred = scores >= t
        tp = int((pred & (y==1)).sum()); flagged = int(pred.sum()); positives=int(y.sum())
        p = tp/flagged if flagged else 0.; r=tp/positives if positives else 0.
        f = 2*p*r/(p+r) if p+r else 0.
        rows.append((float(t),p,r,f))
    feasible = [r for r in rows if r[1] >= MIN_PRECISION and r[2] >= MIN_RECALL]
    # F1 fallback is explicitly flagged; higher precision wins exact F1 ties.
    t,p,r,f = max(feasible or rows, key=lambda row:(row[3],row[1],row[0]))
    return dict(threshold=t,precision=p,recall=r,f1=f,constraints_met=bool(feasible))


def select_and_fit(df, seed):
    y=df[TARGET].to_numpy(); cv=list(StratifiedKFold(4,shuffle=True,random_state=seed).split(df,y))
    candidates=[]
    for kind,C,weight in itertools.product(FEATURE_SETS,C_VALUES,WEIGHTS):
        x=features(df,kind)
        scores=cross_val_predict(pipeline(C,weight),x,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
        # Mean within-fold AP avoids comparing scales of differently fit folds.
        ap=float(np.mean([average_precision_score(y[val],scores[val]) for _,val in cv]))
        candidates.append((ap,kind,C,weight,scores))
    # Stable tie-break: simpler set, stronger regularization, no weighting.
    ap,kind,C,weight,scores=max(candidates,key=lambda v:(v[0],v[1]=='core',-v[2],v[3] is None))
    threshold=choose_threshold(y,scores)
    model=pipeline(C,weight).fit(features(df,kind),y)
    settings=dict(feature_set=kind,C=C,class_weight=weight,inner_average_precision=ap,**threshold)
    return model,settings


def evaluate_one(train,test,seed):
    model,settings=select_and_fit(train,seed)
    score=model.predict_proba(features(test,settings['feature_set']))[:,1]
    labels=(score>=settings['threshold']).astype(int)
    y=test[TARGET].to_numpy()
    return model,settings,metrics(y,score,labels),score,labels


def nested_evaluation(df):
    folds=[]; repeats=[]; records=[]
    for seed in SEEDS:
        y=df[TARGET].to_numpy(); scores=np.empty(len(df)); labels=np.empty(len(df),dtype=int)
        splitter=StratifiedKFold(5,shuffle=True,random_state=seed)
        for i,(tr,te) in enumerate(splitter.split(df,y),1):
            _,settings,result,s,p=evaluate_one(df.iloc[tr],df.iloc[te],seed+i)
            scores[te]=s; labels[te]=p
            folds.append(dict(seed=seed,fold=i,train_n=len(tr),feature_set=settings['feature_set'],C=settings['C'],
                              class_weight=settings['class_weight'],threshold=settings['threshold'],
                              validation_constraints_met=settings['constraints_met'],inner_average_precision=settings['inner_average_precision'],**result))
        # One out-of-fold prediction per customer per repeat. Repeats are dependent.
        repeats.append(dict(seed=seed,**metrics(y,scores,labels)))
        records.append((seed, scores, labels))
    return pd.DataFrame(folds),pd.DataFrame(repeats),records


def fairness(df,records):
    """Descriptive subgroup audit; first outer repeat only avoids duplicate counting."""
    _,score,pred=records[0]; y=df[TARGET].to_numpy(); groups=df[['Age','Location','Employment_Status','Credit_Card_Type']].copy()
    groups['Age']=pd.cut(groups['Age'],bins=[0,29,44,59,120],labels=['18–29','30–44','45–59','60+'])
    groups['Employment_Status']=groups['Employment_Status'].replace({'EMP':'Employed','employed':'Employed','retired':'Retired'})
    out=[]
    for col in groups:
        for group in groups[col].dropna().unique():
            mask=(groups[col]==group).to_numpy(); yy=y[mask]; pp=pred[mask]; n=len(yy); pos=int(yy.sum())
            out.append(dict(attribute=col,group=str(group),n=n,positives=pos,flag_rate=float(pp.mean()),
                precision=float(precision_score(yy,pp,zero_division=0)) if pp.sum() else None,
                recall=float(recall_score(yy,pp,zero_division=0)) if pos else None,
                fpr=float(pp[yy==0].mean()) if (yy==0).any() else None,
                small_sample=(n<30 or pos<10)))
    return pd.DataFrame(out)
