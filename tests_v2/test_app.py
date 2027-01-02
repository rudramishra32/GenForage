import json
import unittest
from genforage_v2.app import create_app,ROOT
from genforage_v2.web_scoring import PRESETS,score_preset
from genforage_v2.data_upgrade import generate_synthetic,SYN_FEATURES
from genforage_v2.model import pipeline,TARGET
import pandas as pd
import numpy as np

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.client=create_app().test_client()
    def test_report_links_and_source_separation(self):
        r=self.client.get('/')
        self.assertEqual(r.status_code,200)
        for text in [b'NOT VALIDATED FOR CUSTOMER DECISIONS',b'0.2695',b'0.4966',b'Original workbook',b'Separate synthetic experiment',b'id="journey"',b'id="results"']:
            self.assertIn(text,r.data)
        self.assertEqual(self.client.post('/',data={'Income':5}).status_code,405)
    def test_synthetic_scenarios(self):
        for key,preset in PRESETS.items():
            r=self.client.get('/predict',query_string={'scenario':key})
            self.assertEqual(r.status_code,200);self.assertIn(preset['label'].encode(),r.data)
        self.assertEqual(self.client.get('/predict?scenario=bad').status_code,400)
        self.assertEqual(self.client.get('/predict?scenario=moderate&scenario=moderate').status_code,400)
        self.assertEqual(self.client.get('/predict?scenario=moderate&Income=10000').status_code,400)
        self.assertEqual(self.client.post('/predict',data={'Income':5}).status_code,405)
    def test_fairness_and_health(self):
        r=self.client.get('/fairness')
        self.assertEqual(r.status_code,200);self.assertIn(b'Not a fairness certification',r.data)
        j=self.client.get('/api/health').json
        self.assertEqual(j['mode'],'synthetic-learning-only');self.assertEqual(j['original_rows'],500);self.assertEqual(j['synthetic_rows'],5000)
        with self.client.get('/static/site.css') as css:
            self.assertEqual(css.status_code,200)
        self.assertEqual(self.client.get('/data/Delinquency_prediction_dataset.xlsx').status_code,404)
    def test_export_matches_classifier(self):
        artifact=json.loads((ROOT/'reports/data_quality/synthetic_model.json').read_text())
        df=generate_synthetic();tr=df[df.Split.eq('train')]
        model=pipeline(C=1.,class_weight=None).fit(tr[SYN_FEATURES],tr[TARGET])
        for key,preset in PRESETS.items():
            row={field:(np.nan if preset[field] is None else preset[field]) for field in SYN_FEATURES}
            expected=model.predict_proba(pd.DataFrame([row]))[0,1]
            self.assertAlmostEqual(score_preset(artifact,key)['score'],expected,places=12)
