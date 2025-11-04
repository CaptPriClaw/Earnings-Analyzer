import pathlib

# Get the project root directory
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent

# Define the path to the sentiment model
SENTIMENT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model"

# Define the path to the ASR model
ASR_MODEL_PATH = PROJECT_ROOT / "models" / "asr_model"

# --- ADD THIS ---
# Define the path to the NER model
NER_MODEL_PATH = PROJECT_ROOT / "models" / "ner_model"