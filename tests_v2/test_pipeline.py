import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from genforage_v2.model import DATA,CORE,TARGET,ID,load_data,features,pipeline,quality_summary,workbook_digest
from genforage_v2.evaluate import choose_threshold,metrics,select_and_fit,evaluate_one
from genforage_v2.predict import example_score,EXAMPLE

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=load_data(); cls.digest=workbook_digest()
        cls.model,cls.settings=select_and_fit(cls.df.iloc[:400],42)
        cls.bundle={'pipeline':cls.model,'settings':cls.settings,'core_features':CORE}
    def test_source_integrity_and_labels(self):
        self.assertEqual(len(self.df),500);self.assertEqual(int(self.df[TARGET].sum()),80)
        self.assertEqual(workbook_digest(),self.digest);self.assertTrue(self.df[ID].is_unique)
    def test_audit_detects_disagreement(self):
        q,_=quality_summary(self.df);self.assertEqual(q['history_disagreements'],428);self.assertEqual(q['rows_with_core_missing'],64)
    def test_features_explicit_no_leakage_or_demographics(self):
        x=features(self.df,'engineered');self.assertEqual(list(x.columns[:6]),CORE)
        for name in [ID,TARGET,'Age','Location','Missed_Payments','Month_1','Employment_Status','Credit_Card_Type']:
            self.assertNotIn(name,x)
    def test_zero_safe_ratio(self):
        x=pd.DataFrame([dict(EXAMPLE,Income=0),dict(EXAMPLE,Income=None)]);self.assertTrue(features(x,'engineered').Loan_to_Income.isna().all())
    def test_imputation_fitted_on_training_only(self):
        tr=self.df.iloc[:400];m=pipeline().fit(features(tr),tr[TARGET]);np.testing.assert_allclose(m.named_steps['impute'].statistics_,features(tr).median().to_numpy())
        self.assertIsInstance(m.named_steps['classifier'],LogisticRegression)
    def test_threshold_constraint_and_fallback(self):
        ok=choose_threshold([1,1,0,0],[.8,.7,.4,.1]);self.assertTrue(ok['constraints_met']);self.assertEqual(ok['f1'],1.)
        bad=choose_threshold([1,0,0,0,0,0,0,0],[.1,.8,.8,.8,.8,.8,.8,.8]);self.assertFalse(bad['constraints_met'])
    def test_constant_baselines(self):
        y=self.df[TARGET].to_numpy();self.assertAlmostEqual(metrics(y,np.ones(500),np.ones(500))['f1'],.27586206896551724)
        self.assertEqual(metrics(y,np.zeros(500),np.zeros(500))['accuracy'],.84)
    def test_score_finite_missing_and_bounds(self):
        self.assertTrue(0<=example_score(self.bundle)['educational_score']<=1)
        self.assertTrue(0<=example_score(self.bundle,dict(EXAMPLE,Income=None))['educational_score']<=1)
        with self.assertRaises(ValueError):example_score(self.bundle,dict(EXAMPLE,Credit_Score=9999))
        with self.assertRaises(ValueError):example_score(self.bundle,dict(EXAMPLE,Loan_Balance=float('inf')))
    def test_saved_bundle_reloads_same(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.joblib';joblib.dump(self.bundle,p)
            self.assertAlmostEqual(example_score(self.bundle)['educational_score'],example_score(joblib.load(p))['educational_score'])
    def test_outer_labels_do_not_influence_model_or_threshold(self):
        # Changing only outer test labels cannot affect training settings or held-out scores.
        train=self.df.iloc[:400];test=self.df.iloc[400:].copy();a=evaluate_one(train,test,42)
        test[TARGET]=1-test[TARGET];b=evaluate_one(train,test,42)
        self.assertEqual(a[1],b[1]);np.testing.assert_allclose(a[3],b[3]);np.testing.assert_array_equal(a[4],b[4])

if __name__=='__main__':unittest.main()
