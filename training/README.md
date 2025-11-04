# Model Training

This folder contains the Python scripts used to create the machine learning models for the `Earnings Analyzer` application.

The application code in the root folder **depends on the models created by these scripts.**

## Workflow

You must run these scripts from the main project folder to populate the `models/` directory.

### 1. `train_sentiment.py`
* **What it does:** Loads the `descartes100/enhanced-financial-phrasebank` dataset, fine-tunes a `distilbert-base-uncased` model for financial sentiment, and saves the final model.
* **Output:** Creates the `../models/sentiment_model/` folder.
* **Run this script first.**
    ```powershell
    # From the project root:
    .\.venv\Scripts\python.exe training/train_sentiment.py
    ```

### 2. `download_asr.py`
* **What it does:** Downloads the pre-trained `distil-whisper/distil-large-v3` ASR model from Hugging Face and saves all its components locally.
* **Output:** Creates the `../models/asr_model/` folder.
* **Run this script second.**
    ```powersRhell
    # From the project root:
    .\.venv\Scripts\python.exe training/download_asr.py
    ```

After running both scripts, the main application will be able to load these models and function correctly.