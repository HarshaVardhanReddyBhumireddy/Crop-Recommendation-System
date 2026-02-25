# 🌿 CropSense — Smart Cultivation Advisor

A Flask web app that recommends the best crop to cultivate using a **Random Forest** classifier trained on soil and climate parameters.

**Model accuracy: 99.3%** (on held-out test set)

---

## 📁 Project Structure

```
CropSense/
├── app.py                                        # Flask app — validation + prediction
├── requirements.txt                              # Python dependencies
├── Procfile                                      # Deployment (Heroku / Render / Railway)
├── .gitignore
├── model.pkl                                     # Trained Random Forest model
├── standscaler.pkl                               # Standard scaler
├── minmaxscaler.pkl                              # MinMax scaler
├── Crop_recommendation.csv                       # Training dataset (2200 rows, 22 crops)
├── Crop_Recommendation_Using_Machine_Learning.ipynb  # Original EDA notebook
└── templates/
    └── index.html                                # Frontend UI
```

---

## 🚀 Run Locally

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 📊 Input Features & Valid Ranges

| Feature     | Unit          | Min   | Max    |
|-------------|---------------|-------|--------|
| Nitrogen    | ratio         | 0     | 140    |
| Phosphorus  | ratio         | 5     | 145    |
| Potassium   | ratio         | 5     | 205    |
| Temperature | °C            | 8.0   | 44.0   |
| Humidity    | %             | 14.0  | 100.0  |
| pH          | –             | 3.5   | 9.94   |
| Rainfall    | mm            | 20.0  | 299.0  |

Values outside the training range are **automatically clipped** and the user is warned.

---

## ✅ Validation

**Client-side (JavaScript)**
- Blocks submit if any field is empty or non-numeric
- Shows live out-of-range clip warning on blur

**Server-side (Python)**
- Presence, numeric, and finiteness checks
- Range clipping with warning messages in the UI

---

## 🌾 Supported Crops (22)

Rice, Maize, Jute, Cotton, Coconut, Papaya, Orange, Apple, Muskmelon, Watermelon, Grapes, Mango, Banana, Pomegranate, Lentil, Blackgram, Mungbean, Mothbeans, Pigeonpeas, Kidneybeans, Chickpea, Coffee

---

## 🌐 Deploy

### Render / Railway (free tier)
1. Push to GitHub
2. Connect repo → set start command: `gunicorn app:app`

### Heroku
```bash
heroku create your-app-name
git push heroku main
```

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
```
