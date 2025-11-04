import streamlit as st
import torch
import io
import librosa
from pydub import AudioSegment
from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer, \
    AutoModelForSequenceClassification, AutoModelForTokenClassification
from config import SENTIMENT_MODEL_PATH, ASR_MODEL_PATH, NER_MODEL_PATH  # Added NER_MODEL_PATH


# --- MODEL LOADING ---
@st.cache_resource
def load_models():
    """
    Loads and caches all three models: ASR, Sentiment, and NER.
    """
    print("--- LOADING ALL MODELS (this should run only once) ---")

    # --- 1. Load ASR Model ---
    try:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        model_asr = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(ASR_MODEL_PATH),
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True
        )

        processor_asr = AutoProcessor.from_pretrained(str(ASR_MODEL_PATH))

        asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model=model_asr,
            tokenizer=processor_asr.tokenizer,
            feature_extractor=processor_asr.feature_extractor,
            max_new_tokens=128,
            torch_dtype=torch_dtype,
            device=device,
        )
        print("ASR Model Loaded.")
    except Exception as e:
        print(f"Error loading ASR model: {e}")
        st.error(
            f"Fatal Error: Could not load ASR model from {ASR_MODEL_PATH}. Did you run 'download_asr.py'? Error: {e}",
            icon="🚨")
        asr_pipeline = None

    # --- 2. Load Sentiment Model ---
    try:
        tokenizer_sent = AutoTokenizer.from_pretrained(str(SENTIMENT_MODEL_PATH))
        model_sent = AutoModelForSequenceClassification.from_pretrained(str(SENTIMENT_MODEL_PATH))

        sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=model_sent,
            tokenizer=tokenizer_sent
        )
        print("Sentiment Model Loaded.")
    except Exception as e:
        print(f"Error loading sentiment model: {e}")
        st.error(
            f"Fatal Error: Could not load Sentiment model from {SENTIMENT_MODEL_PATH}. Did you run 'train_sentiment.py'? Error: {e}",
            icon="🚨")
        sentiment_pipeline = None

    # --- 3. Load Financial NER Model ---
    try:
        tokenizer_ner = AutoTokenizer.from_pretrained(str(NER_MODEL_PATH))
        model_ner = AutoModelForTokenClassification.from_pretrained(str(NER_MODEL_PATH))

        ner_pipeline = pipeline(
            "ner",
            model=model_ner,
            tokenizer=tokenizer_ner,
            aggregation_strategy="simple"  # Groups 'B-ORG' and 'I-ORG' into one 'ORG'
        )
        print("Financial NER Model Loaded.")
    except Exception as e:
        print(f"Error loading NER model: {e}")
        st.error(
            f"Fatal Error: Could not load NER model from {NER_MODEL_PATH}. Did you run 'download_ner.py'? Error: {e}",
            icon="🚨")
        ner_pipeline = None

    print("--- MODEL LOADING COMPLETE ---")
    return asr_pipeline, sentiment_pipeline, ner_pipeline  # Return all three


# --- PIPELINE FUNCTIONS ---

def run_transcription(asr_pipe, audio_bytes):
    if asr_pipe is None:
        return {"text": "[Error: ASR Model not loaded]"}
    try:
        audio_file = io.BytesIO(audio_bytes)
        sound = AudioSegment.from_file(audio_file)
        wav_io = io.BytesIO()
        sound.export(wav_io, format="wav")
        wav_io.seek(0)
        audio_array, _ = librosa.load(wav_io, sr=16000)

        result = asr_pipe(audio_array.copy(), chunk_length_s=30, batch_size=8, return_timestamps=True)

        return result
    except Exception as e:
        return {"text": f"[Error during transcription: {e}]"}


def run_sentiment_analysis(sentiment_pipe, text):
    if sentiment_pipe is None:
        return {'label': 'ERROR', 'score': 0.0}
    try:
        result = sentiment_pipe(text, truncation=True, max_length=512)
        return result[0]
    except Exception as e:
        print(f"Sentiment analysis error: {e}")
        return {'label': 'ERROR', 'score': 0.0}


# ---
# --- UPDATED NER FUNCTION ---
# ---
def run_ner_extraction(ner_pipe, text):
    """
    Takes text and the NER pipeline, returns extracted key entities.
    """
    if ner_pipe is None:
        return {"error": "NER Model not loaded"}
    try:
        max_len = 50000
        truncated_text = text[:max_len]

        print("Running NER extraction...")
        entities = ner_pipe(truncated_text)
        print("NER extraction complete.")

        # ---
        # --- THIS IS THE FIX ---
        # ---
        # The new model finds ORG (Organizations), PER (Persons), and LOC (Locations)
        key_entities = {
            "ORG": [],
            "PER": [],
            "LOC": []
        }
        # ---
        # --- END OF FIX ---
        # ---

        for entity in entities:
            entity_type = entity.get("entity_group")
            entity_word = entity.get("word")

            if entity_type in key_entities and entity_word:
                key_entities[entity_type].append(entity_word.replace("##", ""))

        for key in key_entities:
            key_entities[key] = sorted(list(set(key_entities[key])))

        return key_entities

    except Exception as e:
        print(f"NER extraction error: {e}")
        return {"error": f"Error during NER: {e}"}