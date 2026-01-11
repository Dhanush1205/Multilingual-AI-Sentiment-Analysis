import pandas as pd
import re
from sklearn.model_selection import train_test_split
from config import DATA_FILE

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Simple cleanup: remove special characters but keep some punctuation relevant to sentiment like !
    text = re.sub(r'[^a-zA-Z\u0900-\u097F\u0C00-\u0C7F\u0B80-\u0BFF\s!]', '', text) 
    # The above regex attempts to keep Devanagari (\u0900-\u097F), Telugu (\u0C00-\u0C7F), Tamil (\u0B80-\u0BFF)
    # This is a basic cleaner.
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_preprocess():
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)
    
    print("Cleaning text...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Split
    # We want a balanced split per language if possible, but random split is fine for now
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['language'])
    
    print(f"Data split: Train {len(train_df)}, Test {len(test_df)}")
    return train_df, test_df

if __name__ == "__main__":
    load_and_preprocess()
