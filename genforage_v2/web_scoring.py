"""Serve only predefined fictional examples from the exported synthetic LR."""
import math

PRESETS = {
    'lower': {'label':'Fictional lower-exposure example','Income':85000,'Credit_Score':720,'Credit_Utilization':.19,'Loan_Balance':15000,'Debt_to_Income_Ratio':.17,'Account_Tenure':8,'Missed_Payments':0,'Late_Payments':0},
    'moderate': {'label':'Fictional moderate-exposure example','Income':65000,'Credit_Score':595,'Credit_Utilization':.59,'Loan_Balance':31000,'Debt_to_Income_Ratio':.34,'Account_Tenure':5,'Missed_Payments':2,'Late_Payments':1},
    'higher': {'label':'Fictional higher-exposure example','Income':45000,'Credit_Score':470,'Credit_Utilization':.93,'Loan_Balance':43000,'Debt_to_Income_Ratio':.62,'Account_Tenure':2,'Missed_Payments':4,'Late_Payments':1},
    'missing': {'label':'Fictional missing-income example','Income':None,'Credit_Score':640,'Credit_Utilization':.42,'Loan_Balance':22000,'Debt_to_Income_Ratio':.25,'Account_Tenure':10,'Missed_Payments':1,'Late_Payments':1},
}

def score_preset(model, key):
    if model.get('origin')!='SYNTHETIC_SIMULATION_ONLY' or key not in PRESETS:
        raise ValueError('Only listed fictional scenarios are permitted.')
    sample=PRESETS[key]
    fields=model['feature_names'];raw=[sample[f] for f in fields]
    values=[median if val is None else float(val) for val,median in zip(raw,model['medians'])]
    ind=[float(raw[i] is None) for i in model['missing_indicator_indices']]
    values+=ind
    names=fields+['Missing: '+fields[i] for i in model['missing_indicator_indices']]
    contributions=[(v-m)/s*w for v,m,s,w in zip(values,model['means'],model['scales'],model['weights'])]
    logit=model['intercept']+sum(contributions)
    probability=1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))
    return {'label':sample['label'],'inputs':{f:sample[f] for f in fields},'score':probability,
            'threshold':model['threshold'],'crossed':probability>=model['threshold'],
            'drivers':sorted(zip(names,contributions),key=lambda a:abs(a[1]),reverse=True)}
