# Cyberbullying Detector

A Flask web application for detecting cyberbullying in tweets/text using a hybrid machine learning model (TensorFlow/Keras).

[![UI Preview](https://via.placeholder.com/800x400/6c5ce7/ffffff?text=Cyberbullying+Detector)](http://127.0.0.1:5000)

## 🚀 Features
- Real-time text analysis
- Confidence scores & probability breakdown chart
- Modern glassmorphism UI (Bootstrap + Chart.js)
- Pre-trained hybrid model

## 📋 Files
| File | Description |
|------|-------------|
| `app.py` | Flask backend + model inference |
| `templates/index.html` | Responsive frontend |
| `hybrid_model.h5` | Trained hybrid ML model |
| `tokenizer.pkl` | Text tokenizer |
| `label_mapping.pkl` | Class labels |
| `requirements.txt` | Dependencies |

## 🛠️ Quick Start (Local)
```bash
pip install -r requirements.txt
python app.py
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000)

## 🔮 Model
Hybrid model predicts cyberbullying classes with labels from `label_mapping.pkl`.

## 📊 Deployment
- Render/Heroku: Set env vars, use gunicorn
- Models hosted (h5/pkl)

## License
MIT
