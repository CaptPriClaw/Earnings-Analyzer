from huggingface_hub import snapshot_download
import torch


def main():
    print("--- Starting NER Model Download ---")

    # ---
    # --- THIS IS THE FIX ---
    # ---
    # This model is 100% public and one of the most popular NER models.
    # It will download without any 401 error.
    model_id = "dslim/bert-base-NER"
    # ---
    # --- END OF FIX ---
    # ---

    final_model_path = "./models/ner_model"

    print(f"Downloading model files for: {model_id}...")
    print(f"This will save them directly to: {final_model_path}")

    snapshot_download(
        repo_id=model_id,
        local_dir=final_model_path,
        ignore_patterns=["*.flax.h5", "*.tf_model.h5"],
        local_dir_use_symlinks=False
    )

    print("--- NER model files downloaded and saved successfully. ---")


if __name__ == "__main__":
    main()