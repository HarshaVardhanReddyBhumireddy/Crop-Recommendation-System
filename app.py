from flask import Flask, request, render_template
import numpy as np
import pickle

# ── Load models ───────────────────────────────────────────────────────────────
model = pickle.load(open('model.pkl', 'rb'))
sc    = pickle.load(open('standscaler.pkl', 'rb'))
mx    = pickle.load(open('minmaxscaler.pkl', 'rb'))

app = Flask(__name__)

# ── Input feature configuration ───────────────────────────────────────────────
# min/max derived from the training dataset (Crop_recommendation.csv)
FEATURES = [
    {'key': 'Nitrogen',    'label': 'Nitrogen',     'unit': 'ratio', 'min': 0,    'max': 140,   'placeholder': '90'},
    {'key': 'Phosporus',   'label': 'Phosphorus',   'unit': 'ratio', 'min': 5,    'max': 145,   'placeholder': '42'},
    {'key': 'Potassium',   'label': 'Potassium',    'unit': 'ratio', 'min': 5,    'max': 205,   'placeholder': '43'},
    {'key': 'Temperature', 'label': 'Temperature',  'unit': '°C',    'min': 8.0,  'max': 44.0,  'placeholder': '25.4'},
    {'key': 'Humidity',    'label': 'Humidity',     'unit': '%',     'min': 14.0, 'max': 100.0, 'placeholder': '82'},
    {'key': 'pH',          'label': 'pH Value',     'unit': '0–14',  'min': 3.5,  'max': 9.94,  'placeholder': '6.5'},
    {'key': 'Rainfall',    'label': 'Rainfall',     'unit': 'mm',    'min': 20.0, 'max': 299.0, 'placeholder': '120'},
]


def validate_and_clip(form_data):
    """
    Validate all fields and clip values to training range.
    Returns (values_list, warnings_list, errors_list).
    """
    values   = []
    warnings = []
    errors   = []

    for feat in FEATURES:
        raw = form_data.get(feat['key'], '').strip()

        # Presence check
        if raw == '':
            errors.append(f"{feat['label']} is required.")
            values.append(None)
            continue

        # Numeric check
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{feat['label']} must be a valid number.")
            values.append(None)
            continue

        # Finite check
        if not np.isfinite(val):
            errors.append(f"{feat['label']} must be a finite number.")
            values.append(None)
            continue

        # Range clip
        lo, hi = feat['min'], feat['max']
        if val < lo:
            warnings.append(
                f"{feat['label']} value {val} is below the minimum ({lo} {feat['unit']}). Clipped to {lo}."
            )
            val = lo
        elif val > hi:
            warnings.append(
                f"{feat['label']} value {val} exceeds the maximum ({hi} {feat['unit']}). Clipped to {hi}."
            )
            val = hi

        values.append(val)

    return values, warnings, errors


@app.route('/')
def index():
    return render_template('index.html', features=FEATURES)


@app.route('/predict', methods=['POST'])
def predict():
    values, warnings, errors = validate_and_clip(request.form)

    if errors:
        return render_template('index.html',
                               features=FEATURES,
                               errors=errors,
                               warnings=warnings,
                               form_data=request.form)

    # Predict
    arr = np.array(values, dtype=float).reshape(1, -1)
    arr_mx = mx.transform(arr)
    arr_sc = sc.transform(arr_mx)
    prediction = model.predict(arr_sc)

    crop = str(prediction[0]).capitalize()
    result = f"{crop} is the best crop to be cultivated right there"

    return render_template('index.html',
                           features=FEATURES,
                           result=result,
                           crop=crop,
                           warnings=warnings,
                           form_data=request.form)


if __name__ == '__main__':
    app.run(debug=True)