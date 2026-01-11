from flask import Flask, render_template, jsonify, request
import sys
import os
import json
import joblib
import subprocess
import threading
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Fix path to import src
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, 'src'))

from config import BASELINE_MODEL_PATH, TRANSFORMER_SAVE_PATH, EVAL_RESULTS_FILE
from preprocess import clean_text

app = Flask(__name__)

# Global Models
baseline_model = None
transformer_model = None
transformer_tokenizer = None

def load_models_memory():
    global baseline_model, transformer_model, transformer_tokenizer
    print("Loading models into memory...")
    
    # Load Baseline
    if os.path.exists(BASELINE_MODEL_PATH):
        try:
            baseline_model = joblib.load(BASELINE_MODEL_PATH)
            print("Baseline model loaded.")
        except Exception as e:
            print(f"Failed to load baseline: {e}")
            
    # Load Transformer (Optional for startup)
    if os.path.exists(TRANSFORMER_SAVE_PATH):
        try:
            transformer_model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_SAVE_PATH)
            transformer_tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_SAVE_PATH)
            print("Transformer model loaded.")
        except Exception as e:
            print(f"Failed to load transformer: {e}")

load_models_memory()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/results')
def get_results():
    if os.path.exists(EVAL_RESULTS_FILE):
        with open(EVAL_RESULTS_FILE, 'r') as f:
            return jsonify(json.load(f))
    return jsonify({})

@app.route('/train', methods=['POST'])
def train():
    def run_train():
        # Run baseline
        subprocess.run(["python", os.path.join(BASE_DIR, "src", "train_baseline.py")])
        # Run transformer (this might take long)
        subprocess.run(["python", os.path.join(BASE_DIR, "src", "train_transformer.py")])
        # Re-evaluate
        subprocess.run(["python", os.path.join(BASE_DIR, "src", "evaluate.py")])
        
    thread = threading.Thread(target=run_train)
    thread.start()
    return jsonify({"message": "Training started in background. Check terminal for progress."})

@app.route('/evaluate', methods=['POST'])
def evaluate():
    try:
        subprocess.run(["python", os.path.join(BASE_DIR, "src", "evaluate.py")], check=True)
        return jsonify({"message": "Evaluation complete"})
    except Exception as e:
        return jsonify({"message": str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    cleaned = clean_text(text)
    
    # Default to use Baseline if loaded, else Transformer
    model_choice = "baseline" 
    
    label = 0
    conf = "N/A"
    
    if baseline_model:
        pred = baseline_model.predict([cleaned])[0]
        # Probability
        probs = baseline_model.predict_proba([cleaned])[0]
        label = int(pred)
        conf = f"{max(probs)*100:.1f}%"
    else:
        return jsonify({"error": "No model loaded"}), 500
        
    return jsonify({"prediction": label, "confidence": conf, "model": model_choice})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
