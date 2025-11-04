# 📈 Earnings Call Analyzer

This project is a Streamlit web application that uses AI to analyze audio from financial earnings calls.

It takes an audio file (MP3, WAV, etc.) as input and performs two main tasks:
1.  **Speech-to-Text:** Transcribes the entire audio using a `Distil-Whisper` model.
2.  **Sentiment Analysis:** Analyzes the transcribed text to determine if the overall sentiment is `POSITIVE`, `NEGATIVE`, or `NEUTRAL` using a fine-tuned `DistilBERT` model.

## Project Structure

-   `app.py`: The main Streamlit application file.
-   `processing.py`: Contains all core model-loading and processing logic (ASR and sentiment).
-   `config.py`: Defines file paths for the models.
-   `requirements.txt`: A list of all Python dependencies.
-   `models/`: A folder that stores the trained model files. (This is populated by the training notebooks).
-   `training/`: A folder containing the Jupyter Notebooks used to train and download the models.

## How to Run This Application

### 1. Setup

**Install all required libraries:**
```bash
pip install -r requirements.txt

streamlit run app.py

### 2. Subfolder File: `training/README.md`
*(This is in your `training/` folder. It only explains the training process.)*

**Copy this into your `training/README.md` file:**
```markdown
# Model Training

This folder contains the notebooks used to create the machine learning models for the `Earnings Analyzer` application.

The application code in the root folder **depends on the models created by these notebooks.**

## Workflow

You must run these notebooks to populate the main `models/` folder.

### 1. `model_training.ipynb`
* **What it does:** Loads the `descartes100/enhanced-financial-phrasebank` dataset from Hugging Face, fine-tunes a `distilbert-base-uncased` model for financial sentiment, and saves the final model.
* **Output:** Creates the `../models/sentiment_model/` folder.
* **Run this notebook first.**

### 2. `asr_model_downloader.ipynb`
* **What it does:** Downloads the pre-trained `distil-whisper/distil-large-v3` ASR model from Hugging Face and saves all its components locally.
* **Output:** Creates the `../models/asr_model/` folder.
* **Run this notebook second.**

After running both notebooks, the main application will be able to load these models and function correctly.