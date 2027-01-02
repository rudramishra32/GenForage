"""Read-only research report and synthetic-only interactive learning lab."""
import csv
import json
from pathlib import Path
from flask import Flask,render_template,request,abort,jsonify
from .web_scoring import PRESETS,score_preset

ROOT=Path(__file__).resolve().parents[1]

# The interface is fully server-rendered; only same-origin CSS, fonts and
# form submissions are needed. No scripts, plugins, frames or network APIs.
CONTENT_SECURITY_POLICY=(
    "default-src 'none'; script-src 'none'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data:; connect-src 'none'; object-src 'none'; frame-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)

def create_app(report_dir=ROOT/'reports'/'v2',data_dir=ROOT/'reports'/'data_quality'):
    app=Flask(__name__)
    report_dir,data_dir=Path(report_dir),Path(data_dir)
    def read_json(path):return json.loads(path.read_text(encoding='utf-8'))
    def context():
        return dict(report=read_json(report_dir/'metrics.json'),data=read_json(data_dir/'data_upgrade_metrics.json'))
    @app.get('/')
    def index():
        return render_template('report.html',**context())
    @app.get('/predict')
    def predict():
        key=request.args.get('scenario','moderate')
        if key not in PRESETS or set(request.args)-{'scenario'} or len(request.args.getlist('scenario'))>1:abort(400)
        export=read_json(data_dir/'synthetic_model.json')
        return render_template('predict.html',scenario=key,presets=PRESETS,example=score_preset(export,key),**context())
    @app.get('/fairness')
    def fairness():
        with (report_dir/'subgroup_audit.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
        return render_template('fairness.html',rows=rows,**context())
    @app.get('/api/health')
    def health():
        ctx=context(); artifact=read_json(data_dir/'synthetic_model.json')
        if artifact.get('origin')!='SYNTHETIC_SIMULATION_ONLY':abort(503)
        return jsonify(status='ok',version='consolidated-v2',mode='synthetic-learning-only',
                       original_rows=ctx['report']['data_quality']['rows'],synthetic_rows=ctx['data']['synthetic_rows'])
    @app.after_request
    def secure(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='strict-origin-when-cross-origin'
        response.headers['Content-Security-Policy']=CONTENT_SECURITY_POLICY
        response.headers['X-Frame-Options']='DENY'
        response.headers['Permissions-Policy']='camera=(), microphone=(), geolocation=(), payment=(), usb=()'
        response.headers['Cross-Origin-Resource-Policy']='same-origin'
        return response
    return app

if __name__=='__main__':create_app().run(host='127.0.0.1',port=5000,debug=False)
