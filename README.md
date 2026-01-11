# Multilingual Machine Learning System for Indian Language Sentiment Analysis

A comprehensive machine learning project evaluating sentiment analysis across English, Hindi, Telugu, and Tamil. This project features a complete data pipeline, two model architectures (Baseline vs Transformer), and a modern web dashboard.

## 🚀 Features

*   **Multilingual Support**: Processing for English, Hindi, Telugu, and Tamil.
*   **Dual-Model Architecture**:
    *   **Baseline**: TF-IDF Vectorization + Logistic Regression (Fast, Interpretable).
    *   **Transformer**: DistilBERT/XLM-R fine-tuning (State-of-the-art context awareness).
*   **Web Dashboard**:
    *   Interactive Model Comparison Charts.
    *   Language-wise Performance Metric Tables.
    *   Live Text Inference Demo.
    *   Responsible AI & Fairness Analysis.

## 📂 Project Structure

```
├── data/               # Datasets (CSV format)
├── models/             # Saved trained models
├── src/                # Source code
│   ├── data_loader.py  # Dataset download/generation
│   ├── preprocess.py   # Text cleaning and splitting
│   ├── train_baseline.py # Training script for TF-IDF model
│   ├── train_transformer.py # Training script for Deep Learning model
│   ├── evaluate.py     # Evaluation metrics calculation
│   └── config.py       # Configuration
├── app/                # Web Application
│   ├── static/         # CSS/JS assets
│   ├── templates/      # HTML templates
│   └── app.py          # Flask Backend
└── requirements.txt    # Dependencies
```

## 🛠️ Installation & Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Prepare Data**:
    If not already done, run the data loader:
    ```bash
    python src/data_loader.py
    ```

3.  **Train Models**:
    *   **Quick Start (Baseline)**:
        ```bash
        python src/train_baseline.py
        ```
    *   **Advanced (Transformer)**:
        *Note: This requires significant computed resources. Configured for 1 epoch by default.*
        ```bash
        python src/train_transformer.py
        ```

4.  **Evaluate**:
    Generate metrics for the dashboard:
    ```bash
    python src/evaluate.py
    ```

5.  **Run Web App**:
    ```bash
    python app/app.py
    ```
    Open your browser at `http://localhost:5000`.

## 📊 Performance Analysis

The dashboard provides a visual breakdown of how well the models perform across different languages, highlighting the "Performance Gap" often seen in low-resource Indian languages compared to English.

---
*Created as part of the Multilingual Performance Gaps Research Project.*
