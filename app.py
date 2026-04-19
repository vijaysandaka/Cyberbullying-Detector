from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model assets
model = load_model(r'C:\Users\vijay\OneDrive\Documents\cyberbullying_detection[2]\CyberBullying\hybrid_model.h5')
with open(r'C:\Users\vijay\OneDrive\Documents\cyberbullying_detection[2]\CyberBullying\tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)
with open(r'C:\Users\vijay\OneDrive\Documents\cyberbullying_detection[2]\CyberBullying\label_mapping.pkl', 'rb') as f:
    label_mapping = pickle.load(f)
label_mapping = dict(label_mapping)

MAX_LEN = 80

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_text = data.get('text', '')
    sequence = tokenizer.texts_to_sequences([input_text])
    padded = pad_sequences(sequence, maxlen=MAX_LEN)
    preds = model.predict(padded)[0]
    pred_index = np.argmax(preds)
    pred_label = label_mapping[pred_index]
    confidence = float(np.max(preds)) * 100
    probs = [float(p * 100) for p in preds]
    
    return jsonify({
        'prediction': pred_label,
        'confidence': round(confidence, 2),
        'probabilities': probs,
        'labels': list(label_mapping.values())
    })

if __name__ == '__main__':
    app.run(debug=True)
