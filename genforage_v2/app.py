"""Local read-only evaluation dashboard with one fictional example."""
import json
from pathlib import Path
import joblib
from flask import Flask,render_template
from .model import ROOT
from .predict import example_score,EXAMPLE

def create_app(report_dir=ROOT/'reports'/'v2'):
    app=Flask(__name__)
    report_dir=Path(report_dir)
    @app.get('/')
    def index():
        try:
            report=json.loads((report_dir/'metrics.json').read_text(encoding='utf-8'))
        except FileNotFoundError:
            return 'Run python -m genforage_v2.train from the repository root first.',503
        bundle_path=report_dir/'model.joblib'
        example=None
        if bundle_path.exists():
            # Only use a model generated locally by the training command.
            bundle=joblib.load(bundle_path)
            if bundle['dataset_sha256']==report['dataset_sha256']:
                example=example_score(bundle)
        return render_template('report.html',report=report,example=example,inputs=EXAMPLE)
    return app

if __name__=='__main__':create_app().run(host='127.0.0.1',port=5000,debug=False)
