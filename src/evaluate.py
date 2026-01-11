import pandas as pd
import json
import joblib
import torch
import os
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from preprocess import load_and_preprocess
from config import BASELINE_MODEL_PATH, TRANSFORMER_SAVE_PATH, EVAL_RESULTS_FILE

def evaluate_models():
    # Load data (use test set from split)
    _, test_df = load_and_preprocess()
    
    results = {
        'baseline': {},
        'transformer': {},
        'misclassified': []
    }
    
    # 1. Baseline Evaluation
    if os.path.exists(BASELINE_MODEL_PATH):
        print("Evaluating Baseline...")
        try:
            pipeline = joblib.load(BASELINE_MODEL_PATH)
            preds = pipeline.predict(test_df['cleaned_text'])
            
            # Global metrics
            acc = accuracy_score(test_df['label'], preds)
            results['baseline']['global_accuracy'] = acc
            
            # Language-wise
            results['baseline']['per_language'] = {}
            for lang in test_df['language'].unique():
                lang_df = test_df[test_df['language'] == lang]
                y_true = lang_df['label']
                y_pred = pipeline.predict(lang_df['cleaned_text'])
                
                l_acc = accuracy_score(y_true, y_pred)
                p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
                results['baseline']['per_language'][lang] = {
                    'accuracy': l_acc, 'precision': p, 'recall': r, 'f1': f1
                }
                
                # Store misclassified
                # Only storing a few per language to keep JSON small
                mis = lang_df[y_true != y_pred]
                for idx, row in mis.head(2).iterrows():
                    results['misclassified'].append({
                        'model': 'baseline',
                        'language': lang,
                        'text': row['text'],
                        'true_label': int(row['label']),
                        'predicted': int(y_pred[lang_df.index.get_loc(idx)])
                    })
        except Exception as e:
            print(f"Error evaluating baseline: {e}")
            
    # 2. Transformer Evaluation
    if os.path.exists(TRANSFORMER_SAVE_PATH):
        print("Evaluating Transformer...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_SAVE_PATH)
            model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_SAVE_PATH)
            
            # Tokenize test set
            def tokenize(texts):
                return tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
            
            # Do inference in batches or loop (simple loop for clarity)
            all_preds = []
            
            # Optimize: use dataset map? Or simple loop since test set is small (~180 rows)
            model.eval()
            with torch.no_grad():
                for txt in test_df['cleaned_text']:
                    inputs = tokenizer(txt, return_tensors="pt", truncation=True, max_length=64)
                    outputs = model(**inputs)
                    pred_label = torch.argmax(outputs.logits, dim=1).item()
                    all_preds.append(pred_label)
            
            # Metrics
            acc = accuracy_score(test_df['label'], all_preds)
            results['transformer']['global_accuracy'] = acc
            
            results['transformer']['per_language'] = {}
            all_preds = np.array(all_preds)
            test_df = test_df.reset_index(drop=True) # Align indices
            
            for lang in test_df['language'].unique():
                # Filter indices
                indices = test_df.index[test_df['language'] == lang].tolist()
                y_true = test_df.loc[indices, 'label']
                y_pred = all_preds[indices]
                
                l_acc = accuracy_score(y_true, y_pred)
                p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
                results['transformer']['per_language'][lang] = {
                    'accuracy': l_acc, 'precision': p, 'recall': r, 'f1': f1
                }
                 # Store misclassified
                mis_indices = [i for i, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt != yp]
                for i in mis_indices[:2]: # First 2
                    idx = indices[i]
                    results['misclassified'].append({
                        'model': 'transformer',
                        'language': lang,
                        'text': test_df.loc[idx, 'text'],
                        'true_label': int(test_df.loc[idx, 'label']),
                        'predicted': int(y_pred[i])
                    })

        except Exception as e:
            print(f"Error evaluating transformer: {e}")

    # Save
    with open(EVAL_RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"Evaluation complete. Results saved to {EVAL_RESULTS_FILE}")

if __name__ == "__main__":
    evaluate_models()
