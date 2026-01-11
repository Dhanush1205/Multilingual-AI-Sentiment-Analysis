import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from preprocess import load_and_preprocess
from config import TRANSFORMER_SAVE_PATH
import os

MODEL_NAME = "distilbert-base-multilingual-cased"

def train_transformer():
    train_df, test_df = load_and_preprocess()
    
    # For demonstration/speed, you might want to subsample. 
    # But with 883 rows, it's fine to use all.
    
    print(f"Loading Tokenizer ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    def tokenize_function(examples):
        return tokenizer(examples["cleaned_text"], padding="max_length", truncation=True, max_length=64) # Short seq len for speed
    
    # Convert to HF Dataset
    train_dataset = Dataset.from_pandas(train_df[['cleaned_text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['cleaned_text', 'label']])
    
    print("Tokenizing data...")
    train_dataset = train_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)
    
    # Model
    print("Loading Model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # Training Arguments
    # We use very conservative settings for the 'demo' environment
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=1,              # 1 Epoch for demo
        per_device_train_batch_size=4,   # Small batch size for CPU
        per_device_eval_batch_size=8,
        warmup_steps=10,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        no_cuda=True,                    # Force CPU in this env logic just to be safe/predictable or remove if CUDA available
        # logic: if torch.cuda.is_available() else True. But argument is 'no_cuda' -> boolean.
        use_cpu = not torch.cuda.is_available(),
        save_strategy="no",              # Don't save checkpoints to save space
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )
    
    print("Starting Training (this may take a few minutes)...")
    trainer.train()
    
    print(f"Saving model to {TRANSFORMER_SAVE_PATH}...")
    model.save_pretrained(TRANSFORMER_SAVE_PATH)
    tokenizer.save_pretrained(TRANSFORMER_SAVE_PATH)
    print("Model saved.")
    
    # Evaluate
    print("Evaluating...")
    metrics = trainer.evaluate()
    print(metrics)

if __name__ == "__main__":
    train_transformer()
