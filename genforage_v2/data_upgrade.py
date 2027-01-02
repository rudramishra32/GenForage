"""Forage-inspired data quality & synthetic-data experiments; logistic regression only.

Original labels/records are never changed. Generated data are explicitly separate.
Run from repository root: python -m genforage_v2.data_upgrade
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .model import ROOT, DATA, CORE, TARGET, ID, MONTHS, load_data, workbook_digest, pipeline
from .evaluate import metrics, choose_threshold, SEEDS

OUT = ROOT/'reports'/'data_quality'
VARIANTS = ('unweighted', 'class_weight_balanced', 'synthetic_minority_train_only')
SYN_FEATURES = CORE + ['Missed_Payments', 'Late_Payments']


def clean_source(df):
    """Only verified deterministic corrections, preserve original fields and labels."""
    clean = df.copy(deep=True)
    clean['Employment_Status'] = clean.Employment_Status.str.strip().replace(
        {'EMP':'Employed','employed':'Employed','retired':'Retired'})
    for col in ['Credit_Card_Type','Location',*MONTHS]:
        clean[col] = clean[col].str.strip()
    clean['Missed_Count_From_Six_Months'] = clean[MONTHS].eq('Missed').sum(axis=1)
    clean['Late_Count_From_Six_Months'] = clean[MONTHS].eq('Late').sum(axis=1)
    clean['Payment_Count_Mismatch'] = clean.Missed_Payments.ne(clean.Missed_Count_From_Six_Months)
    clean['Credit_Utilization_Over_Limit'] = clean.Credit_Utilization.gt(1)
    for col in CORE:
        clean[f'{col}_Missing'] = clean[col].isna()
    clean['Data_Origin'] = 'Provided Forage workbook (not generated)'
    assert clean[ID].equals(df[ID]) and clean[TARGET].equals(df[TARGET])
    return clean


def style_writer(writer):
    from openpyxl.styles import Alignment, Font, PatternFill
    for ws in writer.book.worksheets:
        ws.freeze_panes='A2'; ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.font=Font(bold=True,color='FFFFFF'); cell.fill=PatternFill('solid',fgColor='183A52')
        for col in ws.columns:
            header=str(col[0].value or '')
            width=min(78,max(14,len(header)+2,max(len(str(c.value or '')) for c in col)+2))
            ws.column_dimensions[col[0].column_letter].width=width
            for cell in col:
                if isinstance(cell.value,float):cell.number_format='0.0000'
                cell.alignment=Alignment(vertical='top',wrap_text=True)


def write_cleaned(df, clean, path, repeats=None):
    affected=clean.Employment_Status.ne(df.Employment_Status)
    audit=pd.DataFrame([
        {'check':'Rows retained','count':len(clean),'action':'All source rows retained'},
        {'check':'Original positive labels retained','count':int(clean[TARGET].sum()),'action':'No outcome labels edited'},
        {'check':'Employment category aliases normalized','count':int(affected.sum()),'action':'EMP/employed -> Employed; retired -> Retired'},
        {'check':'Payment-count mismatch','count':int(clean.Payment_Count_Mismatch.sum()),'action':'Original count retained, monthly count computed separately; window unverified'},
        {'check':'Over-limit utilization','count':int(clean.Credit_Utilization_Over_Limit.sum()),'action':'Flagged, not silently clipped'},
        {'check':'Source rows with missing core values','count':int(clean[CORE].isna().any(axis=1).sum()),'action':'Kept missing; imputed inside training folds only'},
    ])
    fields=pd.DataFrame([
        {'field':ID,'role':'Identifier only'}, {'field':TARGET,'role':'Original binary label, unchanged'},
        *[{'field':c,'role':'Financial input; timestamp unknown, median impute within training fold only'} for c in CORE],
        {'field':'Employment_Status','role':'Normalized alias, audit only'},
        *[{'field':c,'role':'Original source, timing unknown; not a cleared predictive input'} for c in ['Missed_Payments',*MONTHS]],
        {'field':'Missed_Count_From_Six_Months','role':'Derived directly from month records; NOT a verified correction to original count'},
        {'field':'Payment_Count_Mismatch','role':'Audit only; retrieve source history with verified periods'},
        {'field':'Credit_Utilization_Over_Limit','role':'Audit flag; utilization >1 may be valid excess balance'},
        {'field':'Age, Location, Credit_Card_Type','role':'Audit only, excluded from model'},
        {'field':'*_Missing','role':'Row-level evidence; do not impute this entire workbook before splitting'}
    ])
    with pd.ExcelWriter(path,engine='openpyxl') as w:
        clean.to_excel(w,sheet_name='Cleaned source',index=False)
        audit.to_excel(w,sheet_name='Change audit',index=False)
        fields.to_excel(w,sheet_name='Field dictionary',index=False)
        if repeats is not None:
            repeats.to_excel(w,sheet_name='Original validation repeats',index=False)
            repeats.groupby('variant')[['f1','precision','recall','roc_auc','average_precision']].mean().to_excel(w,sheet_name='Original comparison')
        pd.DataFrame({'Note':['NOT a new independent dataset. 500 provided rows and original labels are preserved.',
            'Unknown observation and outcome dates; no new factual information can be inferred.',
            'No synthetic rows are mixed with the source in this workbook.',
            'Use a split-first training workflow. This workbook retains financial missing values by design.']}).to_excel(w,sheet_name='Read me',index=False)
        style_writer(w)
    return audit


def augment_training(x,y,seed):
    """Synthetic/jittered positive replicas ONLY of the current fit rows.

    Labels inherit the training anchor; this is an augmentation assumption,
    not an observed outcome. The caller must never pass a validation/test set.
    """
    rng=np.random.default_rng(seed)
    y=np.asarray(y,dtype=int)
    n_pos=int(y.sum());n_neg=len(y)-n_pos
    if n_pos==0 or n_pos>=n_neg: return x.copy(),y.copy(),0
    pool=np.flatnonzero(y==1)
    n_add=n_neg-n_pos
    anchor=x.iloc[rng.choice(pool,n_add,replace=True)].copy().reset_index(drop=True)
    for col in CORE:
        series=x[col].dropna()
        if series.empty:continue
        iqr=float(series.quantile(.75)-series.quantile(.25))
        arr=anchor[col].to_numpy(dtype=float)
        perturb=rng.normal(0,.03*iqr,len(anchor))
        generated=arr+perturb
        if col in ('Credit_Score','Account_Tenure'): generated=np.rint(generated)
        anchor[col]=np.where(np.isnan(arr),np.nan,np.clip(generated,float(series.min()),float(series.max())))
    return pd.concat([x,anchor],ignore_index=True),np.r_[y,np.ones(n_add,dtype=int)],n_add


def fit_variant(x,y,variant,seed):
    weight='balanced' if variant=='class_weight_balanced' else None
    n=0
    if variant=='synthetic_minority_train_only':x,y,n=augment_training(x,y,seed)
    return pipeline(C=1.,class_weight=weight).fit(x,y),n


def evaluate_augmentation(df):
    """Same fixed LR hyperparameter, three data-handling variants, repeated nested folds."""
    x=df[CORE].astype(float);y=df[TARGET].to_numpy()
    out=[];folds=[]
    for seed in SEEDS:
        for variant in VARIANTS:
            scores=np.empty(len(y));pred=np.empty(len(y),dtype=int)
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y),1):
                xt=x.iloc[tr];yt=y[tr]
                inner=np.empty(len(tr))
                for j,(a,b) in enumerate(StratifiedKFold(4,shuffle=True,random_state=seed+fold).split(xt,yt),1):
                    model,_=fit_variant(xt.iloc[a],yt[a],variant,seed+fold*100+j)
                    inner[b]=model.predict_proba(xt.iloc[b])[:,1]
                threshold=choose_threshold(yt,inner)
                model,added=fit_variant(xt,yt,variant,seed+fold)
                scores[te]=model.predict_proba(x.iloc[te])[:,1]
                pred[te]=(scores[te]>=threshold['threshold']).astype(int)
                folds.append(dict(variant=variant,seed=seed,fold=fold,source_train_rows=len(tr),synthetic_added=added,
                    original_test_rows=len(te),threshold=threshold['threshold'],validation_constraints_met=threshold['constraints_met'],
                    **metrics(y[te],scores[te],pred[te])))
            out.append(dict(variant=variant,seed=seed,**metrics(y,scores,pred)))
    return pd.DataFrame(out),pd.DataFrame(folds)


def generate_synthetic():
    """Independent, invented accounts; no source labels or customer rows used.

    Hypotheses: lower score, utilization, DTI and historical missed/late payments
    increase risk. A noisy latent risk component and Bernoulli outcomes prevent
    deterministic copying of target labels. This is a sandbox with stipulated signal.
    """
    parts=[]
    for split,seed,n,start in [('train',5401,3000,'2024-01-01'),('validation',5402,1000,'2025-01-01'),('test',5403,1000,'2026-01-01')]:
        rng=np.random.default_rng(seed)
        income=np.clip(rng.lognormal(np.log(75000),.5,n),15000,250000)
        credit=np.clip(rng.normal(620,95,n),300,850)
        util=np.clip(rng.beta(2.2,2.6,n)*1.12,.01,1.12)
        loan=np.clip(income*rng.beta(1.7,3.5,n)*1.8,0,180000)
        dti=np.clip(.14+.28*(loan/income)+rng.normal(0,.10,n),.02,1.0)
        tenure=rng.integers(0,21,n)
        history_risk=1/(1+np.exp(-(-1.9+1.5*(util-.5)+.9*(620-credit)/100+1.3*(dti-.3))))
        hist=np.empty((n,6),dtype=object)
        for j in range(6):
            u=rng.random(n); hist[:,j]=np.where(u<history_risk,'Missed',np.where(u<history_risk+.17,'Late','On-time'))
        missed=(hist=='Missed').sum(axis=1); late=(hist=='Late').sum(axis=1)
        # Declared illustrative relationship; parameters are not fitted or chosen to hit a score.
        logit=-2.7+.55*(620-credit)/100+1.1*(util-.5)+1.7*(dti-.3)+.72*missed+.25*late-.018*(tenure-8)+rng.normal(0,.6,n)
        p=1/(1+np.exp(-logit)); outcome=rng.binomial(1,p,n)
        obs=pd.Timestamp(start)+pd.to_timedelta(rng.integers(0,60,n),unit='D')
        part=pd.DataFrame({ID:[f'SYN-{split.upper()}-{i:05d}' for i in range(n)],'Data_Origin':'SYNTHETIC_SIMULATION',
            'Split':split,'Observation_Date':obs,'Payment_History_Start':obs-pd.Timedelta(days=180),
            'Payment_History_End':obs-pd.Timedelta(days=1),'Outcome_Window_End':obs+pd.Timedelta(days=90),
            'Income':np.round(income,2),'Credit_Score':np.round(credit).astype(int), 'Credit_Utilization':np.round(util,5),
            'Loan_Balance':np.round(loan,2),'Debt_to_Income_Ratio':np.round(dti,5),'Account_Tenure':tenure,
            'Missed_Payments':missed,'Late_Payments':late,TARGET:outcome})
        for j,col in enumerate(MONTHS):part[col]=hist[:,j]
        # Missing observations are injected independently of label, never removed/filled before split.
        for col,rate in [('Income',.08),('Loan_Balance',.06),('Credit_Score',.01)]:
            part.loc[rng.random(n)<rate,col]=np.nan
        parts.append(part)
    return pd.concat(parts,ignore_index=True)


def synthetic_benchmark(df):
    tr=df[df.Split.eq('train')];va=df[df.Split.eq('validation')];te=df[df.Split.eq('test')]
    model=pipeline(C=1.,class_weight=None).fit(tr[SYN_FEATURES],tr[TARGET])
    threshold=choose_threshold(va[TARGET],model.predict_proba(va[SYN_FEATURES])[:,1])
    scores=model.predict_proba(te[SYN_FEATURES])[:,1];labels=(scores>=threshold['threshold']).astype(int)
    base=metrics(te[TARGET],np.ones(len(te)),np.ones(len(te),dtype=int))
    return dict(label='SYNTHETIC BENCHMARK ONLY — not original data performance',
        train_rows=len(tr),validation_rows=len(va),test_rows=len(te),train_positives=int(tr[TARGET].sum()),
        validation_positives=int(va[TARGET].sum()),test_positives=int(te[TARGET].sum()),
        threshold=threshold['threshold'],validation_constraints_met=threshold['constraints_met'],
        test=metrics(te[TARGET],scores,labels),all_positive_baseline=base)


def export_synthetic_model(df, result):
    """Export the exact trained synthetic LR and preprocessing as safe JSON."""
    tr=df[df.Split.eq('train')]
    model=pipeline(C=1.,class_weight=None).fit(tr[SYN_FEATURES],tr[TARGET])
    imp=model.named_steps['impute'];scale=model.named_steps['scale'];clf=model.named_steps['classifier']
    return {'origin':'SYNTHETIC_SIMULATION_ONLY','feature_names':SYN_FEATURES,
            'medians':imp.statistics_.tolist(),'missing_indicator_indices':imp.indicator_.features_.tolist(),
            'means':scale.mean_.tolist(),'scales':scale.scale_.tolist(),'weights':clf.coef_[0].tolist(),
            'intercept':float(clf.intercept_[0]),'threshold':result['threshold'],
            'train_rows':len(tr),'validation_rows':result['validation_rows'],'test_rows':result['test_rows']}


def write_synth(df, result,path):
    with pd.ExcelWriter(path,engine='openpyxl') as w:
        df.to_excel(w,sheet_name='SYNTHETIC accounts',index=False)
        pd.DataFrame([dict(split=k,rows=len(g),delinquent=int(g[TARGET].sum()),prevalence=g[TARGET].mean()) for k,g in df.groupby('Split')]).to_excel(w,sheet_name='Split summary',index=False)
        pd.DataFrame([result['test'],result['all_positive_baseline']],index=['Logistic regression synthetic test','Always positive synthetic test']).to_excel(w,sheet_name='Synthetic results')
        pd.DataFrame({'Note':['FULLY SYNTHETIC: no original customers, no real financial decisions.',
            'Simulated labels were probabilistically generated from assumed risk factors; strong performance on this dataset only shows the model can learn the assumed pattern.',
            'Fixed separate simulated year cohorts and seeds. Model trained on train only; threshold selected on validation; tested on test.',
            'Missing values inserted independently of outcome. All historical counts agree with the six month fields.',
            'Never combine this workbook with the original test set or present its metrics as Forage-data accuracy.']}).to_excel(w,sheet_name='Read me',index=False)
        style_writer(w)


def run(source=DATA,out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    before=workbook_digest(source);raw=load_data(source);clean=clean_source(raw)
    reps,folds=evaluate_augmentation(clean)
    audit=write_cleaned(raw,clean,out/'GenForage_Cleaned_Source.xlsx',reps)
    mean=reps.groupby('variant')[['f1','precision','recall','accuracy','roc_auc','average_precision','flag_rate']].mean()
    synth=generate_synthetic();result=synthetic_benchmark(synth)
    write_synth(synth,result,out/'GenForage_SYNTHETIC_Practice.xlsx')
    (out/'synthetic_model.json').write_text(json.dumps(export_synthetic_model(synth,result),indent=2),encoding='utf-8')
    reps.to_csv(out/'augmentation_repeats.csv',index=False);folds.to_csv(out/'augmentation_folds.csv',index=False)
    audit.to_csv(out/'cleaning_audit.csv',index=False)
    summary={'source_sha256':before,'source_rows':len(raw),'source_positives':int(raw[TARGET].sum()),
        'original_workbook_retrospective_augmentation_mean':mean.to_dict(orient='index'),
        'synthetic_benchmark':result,'synthetic_rows':len(synth),
        'note':'Source test folds contain original rows only. Synthetic sandbox is separate and not evidence of real-world performance.'}
    (out/'data_upgrade_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    assert before==workbook_digest(source)
    print(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=DATA);p.add_argument('--out',type=Path,default=OUT);a=p.parse_args();run(a.data,a.out)
