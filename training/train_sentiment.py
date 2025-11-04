import numpy as np
import evaluate
import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)


def main():
    print("--- Starting Sentiment Model Training (FAST MODE) ---")

    # --- Step 1: Load and Prepare the Dataset ---
    print("Loading dataset 'descartes100/enhanced-financial-phrasebank'...")
    ds = load_dataset("descartes100/enhanced-financial-phrasebank")
    ds = ds.flatten()  # Fix for nested features

    print("Reducing dataset to a small sample (200 examples) for speed.")
    ds_small = ds['train'].select(range(200))  # Use only 200 sentences
    ds_split = ds_small.train_test_split(test_size=0.2, shuffle=True, seed=42)  # Split that 200

    print("Dataset loaded and split.")
    print(ds_split)

    # --- Step 2: Preprocessing & Tokenization ---
    model_name = "distilbert-base-uncased"
    print(f"Loading tokenizer for '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["train.sentence"], padding="max_length", truncation=True)

    print("Tokenizing dataset (this may take a minute)...")
    tokenized_datasets = ds_split.map(tokenize_function, batched=True)

    tokenized_datasets = tokenized_datasets.remove_columns(["train.sentence"])
    tokenized_datasets = tokenized_datasets.rename_column("train.label", "labels")
    tokenized_datasets.set_format("torch")
    print("Tokenization complete.")

    # --- Step 3: Define and Load the Model ---
    labels = ["negative", "neutral", "positive"]
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}

    print(f"Loading model '{model_name}' for sequence classification...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=id2label,
        label2id=label2id
    )

    # --- Step 4: Minimal Training Arguments ---
    print("Using minimal TrainingArguments for maximum compatibility.")
    training_args = TrainingArguments(
        output_dir="./training_output",  # Saves checkpoints here
        num_train_epochs=1,
        per_device_train_batch_size=16,
        logging_steps=10,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
    )

    print("\n--- Starting model training (FAST MODE) ---")
    trainer.train()
    print("--- Training complete. ---")

    # ---
    # --- STEP 5: THIS IS THE FIX ---
    # ---
    # The path is now "./models/sentiment_model" (from the root)
    # NOT "../models/sentiment_model"
    final_model_path = "./models/sentiment_model"
    # ---
    # --- END OF FIX ---
    # ---

    print(f"Saving final model and tokenizer to {final_model_path}...")
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print("--- Model saved successfully. ---")


if __name__ == "__main__":
    main()