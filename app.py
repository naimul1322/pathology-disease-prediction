"""
Pathology Disease Prediction System
Pure Python + Flask — sklearn/scipy/pandas dependency নেই।
Clinical Decision Tree rules (max_depth=3) সরাসরি Python-এ implement করা হয়েছে।
"""

import os
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)


# ─────────────────────────────────────────────
#  Clinical Prediction Logic (Pure Python)
#  Decision Tree max_depth=3 — clinical thresholds
# ─────────────────────────────────────────────

def predict_diseases(sex, hb, rbs, creatinine, esr, hbsag, wbc):
    """
    Clinical rule-based predictor — scikit-learn ছাড়া।
    Returns list of detected disease names.
    """
    detected = []

    # Anemia: Hemoglobin কম
    if sex == 1:  # Male
        if hb < 13.0:
            detected.append('Anemia')
    else:         # Female
        if hb < 12.0:
            detected.append('Anemia')

    # Prediabetes: RBS সামান্য বেশি (7.8 – 11.0 mmol/L)
    if 7.8 <= rbs < 11.1:
        detected.append('Prediabetes')

    # Diabetes: RBS অনেক বেশি (≥ 11.1 mmol/L)
    if rbs >= 11.1:
        detected.append('Diabetes')

    # Kidney Problem: Creatinine বেশি
    if creatinine > 1.3:
        detected.append('Kidney Problem')

    # Inflammation: ESR বেশি
    if esr > 20:
        detected.append('Inflammation')

    # Hepatitis B: HBsAg Positive
    if hbsag == 1:
        detected.append('Hepatitis B')

    # Leukopenia: WBC কম (< 4000)
    if wbc < 4000:
        detected.append('Leukopenia')

    # Leukocytosis: WBC বেশি (> 11000)
    if wbc > 11000:
        detected.append('Leukocytosis')

    return detected


# ─────────────────────────────────────────────
#  Disease Treatment Data
# ─────────────────────────────────────────────

DISEASE_LABELS = [
    'Anemia', 'Prediabetes', 'Diabetes', 'Kidney Problem',
    'Inflammation', 'Hepatitis B', 'Leukopenia', 'Leukocytosis'
]

TREATMENTS = {
    'Anemia': {
        'icon': '🩸',
        'color': '#ef4444',
        'description': 'Low hemoglobin level detected.',
        'medicines': [
            'Iron supplements — as prescribed by doctor',
            'Vitamin B12 — if recommended by doctor',
            'Folic Acid — if recommended by doctor'
        ],
        'advice': [
            'Eat iron-rich foods like spinach, lentils, beans and meat',
            'Avoid tea or coffee right after meals',
            'Repeat a blood test in about 4 weeks'
        ]
    },
    'Prediabetes': {
        'icon': '🍬',
        'color': '#f59e0b',
        'description': 'Blood sugar is higher than normal.',
        'medicines': [
            'Metformin — only if prescribed by doctor',
            'Vitamin D3 — if recommended by doctor'
        ],
        'advice': [
            'Reduce sugar and processed foods',
            'Exercise or walk for at least 30 minutes daily',
            'Check blood sugar regularly'
        ]
    },
    'Diabetes': {
        'icon': '💉',
        'color': '#ea580c',
        'description': 'Blood sugar is significantly higher than normal.',
        'medicines': [
            'Metformin — only if prescribed by doctor',
            'Insulin — only as directed by doctor',
            'Other diabetes medicines — as prescribed'
        ],
        'advice': [
            'Follow a low-sugar, healthy diet',
            'Check blood sugar regularly',
            'Test HbA1c every 3 months as advised'
        ]
    },
    'Kidney Problem': {
        'icon': '🫘',
        'color': '#b45309',
        'description': 'Creatinine level may indicate a kidney problem.',
        'medicines': [
            'ACE Inhibitors / ARBs — only if prescribed',
            'Phosphate binders — only if prescribed'
        ],
        'advice': [
            'Reduce salt and follow a healthy diet',
            'Drink enough water unless doctor advises otherwise',
            'Avoid Ibuprofen and similar painkillers without advice',
            'Consult a kidney specialist if needed'
        ]
    },
    'Inflammation': {
        'icon': '🔬',
        'color': '#8b5cf6',
        'description': 'High ESR may indicate inflammation.',
        'medicines': [
            'Ibuprofen / Naproxen — only if recommended',
            'Corticosteroids — only if prescribed',
            'Antibiotics — only for confirmed infection'
        ],
        'advice': [
            'Get enough rest and sleep',
            'Eat healthy food with fruits and vegetables',
            'Repeat ESR test if advised',
            'Consult a doctor to find the cause'
        ]
    },
    'Hepatitis B': {
        'icon': '🦠',
        'color': '#0284c7',
        'description': 'Hepatitis B infection was detected.',
        'medicines': [
            'Tenofovir or Entecavir — only if prescribed',
            'Interferon — only if recommended by specialist'
        ],
        'advice': [
            'Avoid alcohol completely',
            'Check liver tests regularly as advised',
            'Vaccinate family members and close contacts',
            'Consult a liver specialist'
        ]
    },
    'Leukopenia': {
        'icon': '🩺',
        'color': '#0284c7',
        'description': 'White blood cell count is lower than normal.',
        'medicines': [
            'G-CSF — only for severe cases under doctor supervision',
            'Antibiotics — only if infection is confirmed'
        ],
        'advice': [
            'Avoid crowded places when possible',
            'Wash hands regularly and keep clean',
            'See a doctor if you develop fever or chills'
        ]
    },
    'Leukocytosis': {
        'icon': '⚗️',
        'color': '#059669',
        'description': 'White blood cell count is higher than normal.',
        'medicines': [
            'Antibiotics — only for confirmed bacterial infection',
            'Anti-inflammatory medicine — if recommended by doctor'
        ],
        'advice': [
            'Find the possible cause of the high WBC count',
            'Repeat CBC test if advised',
            'Follow the doctor\'s treatment plan'
        ]
    },
    'Normal': {
        'icon': '✅',
        'color': '#16a34a',
        'description': 'Your test results are within the normal range.',
        'medicines': ['No medication required'],
        'advice': [
            'Eat a balanced diet and stay active',
            'Drink enough water and sleep 7–8 hours',
            'Have a routine health checkup'
        ]
    }
}


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        sex        = int(request.form.get('sex', 0))
        hb         = float(request.form.get('hemoglobin', 0))
        rbs        = float(request.form.get('rbs', 0))
        creatinine = float(request.form.get('creatinine', 0))
        esr        = float(request.form.get('esr', 0))
        hbsag      = int(request.form.get('hbsag', 0))
        wbc        = float(request.form.get('wbc', 0))

        # Basic validation
        if hb <= 0 or rbs <= 0 or creatinine <= 0 or esr < 0 or wbc <= 0:
            return jsonify({
                'success': False,
                'error': 'Please enter valid positive values for all laboratory fields.'
            }), 400

        detected_diseases = predict_diseases(sex, hb, rbs, creatinine, esr, hbsag, wbc)

        is_normal = len(detected_diseases) == 0
        if is_normal:
            detected_diseases = ['Normal']

        treatment_info = [TREATMENTS[d] for d in detected_diseases]

        return jsonify({
            'success': True,
            'diseases': detected_diseases,
            'treatments': treatment_info,
            'count': 0 if is_normal else len(detected_diseases),
            'is_normal': is_normal
        })

    except ValueError:
        return jsonify({
            'success': False,
            'error': 'Invalid numeric input format. Please check all entries.'
        }), 400
    except Exception as err:
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(err)}'
        }), 500


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  Pathology Disease Prediction — চালু হচ্ছে...")
    print("  Local URL: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host='127.0.0.1', port=5000, debug=True)
