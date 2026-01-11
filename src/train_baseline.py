import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from preprocess import load_and_preprocess
from config import BASELINE_MODEL_PATH

def train_baseline():
    train_df, test_df = load_and_preprocess()
    
    print("Training Baseline Model (TF-IDF + Logistic Regression)...")
    
    # Create Pipeline
    # Tfidf: ngram_range=(1,2) for basic phrase capturing
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
        ('clf', LogisticRegression(max_iter=500))
    ])
    
    pipeline.fit(train_df['cleaned_text'], train_df['label'])
    
    print("Evaluating on Test Set...")
    preds = pipeline.predict(test_df['cleaned_text'])
    print(classification_report(test_df['label'], preds))
    
    print(f"Saving model to {BASELINE_MODEL_PATH}...")
    joblib.dump(pipeline, BASELINE_MODEL_PATH)
    print("Done.")

if __name__ == "__main__":
    train_baseline()
