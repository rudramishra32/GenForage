import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from genforage_v2.model import DATA,CORE,TARGET,ID,MONTHS,load_data,workbook_digest
from genforage_v2.data_upgrade import clean_source,write_cleaned,augment_training,generate_synthetic,synthetic_benchmark,fit_variant

class DataUpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=load_data();cls.clean=clean_source(cls.raw);cls.synth=generate_synthetic()
    def test_original_values_and_labels_preserved(self):
        pd.testing.assert_series_equal(self.raw[TARGET],self.clean[TARGET])
        pd.testing.assert_frame_equal(self.raw[CORE],self.clean[CORE])
        pd.testing.assert_series_equal(self.raw.Missed_Payments,self.clean.Missed_Payments)
        self.assertEqual(len(self.clean),500)
        self.assertEqual(int(self.clean.Payment_Count_Mismatch.sum()),428)
        self.assertEqual(int(self.clean.Employment_Status.ne(self.raw.Employment_Status).sum()),245)
    def test_clean_workbook_roundtrip(self):
        before=workbook_digest()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cleaned.xlsx';write_cleaned(self.raw,self.clean,p)
            reread=load_data(p);pd.testing.assert_series_equal(reread[TARGET],self.raw[TARGET]);self.assertEqual(len(reread),500)
        self.assertEqual(workbook_digest(),before)
    def test_augmentation_balances_only_supplied_rows(self):
        x=self.raw[CORE];y=self.raw[TARGET].to_numpy()
        ax,ay,n=augment_training(x,y,123)
        self.assertEqual(n,340);self.assertEqual(len(ax),840);self.assertEqual(int(ay.sum()),420)
        pd.testing.assert_frame_equal(ax.iloc[:len(x)].reset_index(drop=True),x.astype(float).reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(ay[:len(x)],y)
        for c in CORE:
            self.assertGreaterEqual(ax[c].dropna().min(),x[c].dropna().min())
            self.assertLessEqual(ax[c].dropna().max(),x[c].dropna().max())
    def test_synthetic_separate_and_consistent(self):
        s=self.synth
        self.assertEqual(len(s),5000);self.assertTrue(s[ID].is_unique)
        self.assertTrue(s.Data_Origin.eq('SYNTHETIC_SIMULATION').all())
        self.assertFalse(set(s[ID]) & set(self.raw[ID]))
        np.testing.assert_array_equal(s.Missed_Payments,s[MONTHS].eq('Missed').sum(axis=1))
        self.assertTrue((s.Payment_History_End<s.Observation_Date).all())
        self.assertTrue((s.Observation_Date<s.Outcome_Window_End).all())
        self.assertLess(s.loc[s.Split.eq('train'),'Observation_Date'].max(),s.loc[s.Split.eq('validation'),'Observation_Date'].min())
        self.assertLess(s.loc[s.Split.eq('validation'),'Observation_Date'].max(),s.loc[s.Split.eq('test'),'Observation_Date'].min())
    def test_synthetic_generation_reproducible(self):
        pd.testing.assert_frame_equal(self.synth,generate_synthetic())
    def test_demo_benchmark(self):
        d=synthetic_benchmark(self.synth)
        self.assertEqual(d['test_rows'],1000)
        self.assertTrue(0<=d['test']['f1']<=1)
        self.assertIn('SYNTHETIC BENCHMARK ONLY',d['label'])
    def test_only_logistic_classifier(self):
        from sklearn.linear_model import LogisticRegression
        for mode in ('unweighted','class_weight_balanced','synthetic_minority_train_only'):
            m,_=fit_variant(self.raw[CORE],self.raw[TARGET],mode,42)
            self.assertIsInstance(m.named_steps['classifier'],LogisticRegression)
