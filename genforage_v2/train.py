"""Run from repository root: python -m genforage_v2.train"""
import argparse
import json
import platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from .model import DATA, ROOT, TARGET, CORE, load_data, quality_summary, workbook_digest
from .evaluate import nested_evaluation, evaluate_one, select_and_fit, fairness, metrics


def run(path, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    digest=workbook_digest(path); df=load_data(path); quality,missing=quality_summary(df)
    folds,repeats,records=nested_evaluation(df); groups=fairness(df,records)
    # Exact historical 75-row test split (already reported in v1; not fresh evidence).
    train,test=train_test_split(df,test_size=.15,random_state=42,stratify=df[TARGET])
    _,replay_settings,replay,_,_=evaluate_one(train,test,42)
    # Final educational artifact fit on all available data AFTER assessment.
    model,settings=select_and_fit(df,42)
    y=df[TARGET].to_numpy(); prevalence=float(y.mean())
    base_positive=metrics(y,np.ones(len(y)),np.ones(len(y),dtype=int))
    base_negative=metrics(y,np.zeros(len(y)),np.zeros(len(y),dtype=int))
    averages={c:float(repeats[c].mean()) for c in ['f1','precision','recall','accuracy','roc_auc','average_precision','brier','flag_rate']}
    ranges={c:[float(repeats[c].min()),float(repeats[c].max())] for c in averages}
    report=dict(dataset_sha256=digest,algorithm='Logistic Regression',data_quality=quality,
                versions={'python':platform.python_version(),'pandas':pd.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__},
                nested_cv_mean=averages,nested_cv_repeat_ranges=ranges,
                outer_fold_mean_ranking={c:float(folds[c].mean()) for c in ['roc_auc','average_precision']},all_positive_baseline=base_positive,
                all_negative_baseline=base_negative,constant_prevalence_brier=float(prevalence*(1-prevalence)),
                historical_replay_75=replay,historical_replay_settings=replay_settings,
                final_settings=settings,final_training_n=len(df),
                caution='Retrospective reuse of the same workbook; no independent test set or prediction-time timestamps. Educational only.')
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    folds.to_csv(out/'outer_folds.csv',index=False); repeats.to_csv(out/'repeat_metrics.csv',index=False)
    groups.to_csv(out/'subgroup_audit.csv',index=False)
    joblib.dump({'pipeline':model,'settings':settings,'core_features':CORE,'dataset_sha256':digest},out/'model.joblib')
    with pd.ExcelWriter(out/'GenForage_Evaluation.xlsx',engine='openpyxl') as writer:
        pd.DataFrame([quality]).T.rename(columns={0:'value'}).to_excel(writer,sheet_name='Data quality')
        pd.DataFrame(missing).to_excel(writer,sheet_name='Missing values',index=False)
        pd.DataFrame([averages,base_positive,base_negative],index=['Nested mean','All positive','All negative']).to_excel(writer,sheet_name='Results')
        repeats.to_excel(writer,sheet_name='Repeat results',index=False); folds.to_excel(writer,sheet_name='Outer folds',index=False)
        pd.DataFrame([replay]).to_excel(writer,sheet_name='Historical split replay',index=False)
        groups.to_excel(writer,sheet_name='Subgroup audit',index=False)
        pd.DataFrame(columns=['Pseudonymous_Account_ID','Observation_Date','Outcome_Window_End','Delinquency_in_Outcome_Window',*CORE,'Payment_History_Start','Payment_History_End','Missed_Count_Verified']).to_excel(writer,sheet_name='Future data template',index=False)
        pd.DataFrame([{'field':c,'role':'financial input (timing unverified)'} for c in CORE]+[
            {'field':'Delinquent_Account','role':'target; original labels unchanged'},
            {'field':'Customer_ID','role':'identifier; excluded'}, {'field':'Age, Location, Employment_Status, Credit_Card_Type','role':'audit only; excluded'},
            {'field':'Missed_Payments and Month_1..6','role':'excluded; inconsistent history and unknown timing'}]).to_excel(writer,sheet_name='Field usage',index=False)
        pd.DataFrame([{'note':'One model type only: Logistic Regression. No synthetic customer rows or label changes.'},
                      {'note':'Three repeated five-fold outer CV runs; inner four-fold tuning. Same source workbook previously analyzed; not independent external evaluation.'},
                      {'note':'High recall alone is not sufficient; compare all-positive baseline, precision and average precision.'},
                      {'note':'Subgroups from first repeat only; small sample warning, not fairness certification.'},
                      {'note':'Source workbook preserved. No real decision use.'},
                      {'note':'Future data template: empty schema for a new authorized dataset; observation fields must predate outcome window. Do not fill missing labels with generated outcomes.'}]).to_excel(writer,sheet_name='Read me',index=False)
        from openpyxl.styles import Font, PatternFill, Alignment
        for ws in writer.book.worksheets:
            ws.freeze_panes='A2'; ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]: cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='15344A')
            for col in ws.columns:
                width=min(90,max(12,max(len(str(c.value or '')) for c in col)+2)); ws.column_dimensions[col[0].column_letter].width=width
                for cell in col:
                    if isinstance(cell.value,float): cell.number_format='0.0000'
                    cell.alignment=Alignment(vertical='top',wrap_text=True)
    if digest != workbook_digest(path): raise RuntimeError('Source workbook changed during training')
    print(json.dumps(report,indent=2)); return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=DATA);p.add_argument('--out',type=Path,default=ROOT/'reports'/'v2');a=p.parse_args();run(a.data,a.out)
if __name__=='__main__':main()
