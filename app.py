import logging
import warnings
warnings.filterwarnings('ignore')

# Silence werkzeug request logs
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np

app = Flask(__name__)
app.logger.disabled = True

# Load model and encoders
model = pickle.load(open('salary_model.pkl', 'rb'))
le_gender = pickle.load(open('le_gender.pkl', 'rb'))
le_edu = pickle.load(open('le_edu.pkl', 'rb'))
le_job = pickle.load(open('le_job.pkl', 'rb'))
meta = json.load(open('model_meta.json'))

@app.route('/')
def index():
    return render_template('index.html',
        genders=meta['gender_classes'],
        edu_levels=meta['edu_classes'],
        job_titles=sorted(meta['job_classes']),
        mse=round(meta['mse'], 2),
        r2=round(meta['r2'], 4)
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = int(request.form['age'])
        gender = request.form['gender']
        education = request.form['education']
        job_title = request.form['job_title']
        experience = int(request.form['experience'])

        gender_enc = le_gender.transform([gender])[0]
        edu_enc = le_edu.transform([education])[0]
        job_enc = le_job.transform([job_title])[0]

        features = np.array([[age, gender_enc, edu_enc, job_enc, experience]])
        prediction_usd = model.predict(features)[0]
        USD_TO_INR = 94.45
        prediction_inr = prediction_usd * USD_TO_INR

        return jsonify({'salary': round(prediction_inr, 2), 'error': None})
    except Exception as e:
        return jsonify({'salary': None, 'error': str(e)})

if __name__ == '__main__':
    print("Starting...", flush=True)
    app.run(debug=False)
    
import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
