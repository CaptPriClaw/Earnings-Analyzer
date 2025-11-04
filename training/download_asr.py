from huggingface_hub import snapshot_download
import torch

def main():
    print("--- Starting ASR Model Download (Robust Mode) ---")

    model_id = "distil-whisper/distil-large-v3"
    final_model_path = "./models/asr_model" # This path is correct

    print(f"Downloading model files for: {model_id}...")
    print(f"This will save them directly to: {final_model_path}")
    print("(This is large and may take time)...")

    # This command downloads all model files directly to the specified directory.
    # It is much safer than loading and re-saving.
    snapshot_download(
        repo_id=model_id,
        local_dir=final_model_path,
        ignore_patterns=["*.flax.h5", "*.tf_model.h5", "*.ckpt", "*.h5"], # We only want PyTorch/Safetensors
        local_dir_use_symlinks=False # Important for Windows
    )

    print("--- ASR model files downloaded and saved successfully. ---")

if __name__ == "__main__":
    main()