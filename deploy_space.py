from huggingface_hub import HfApi
import os

# ⚠️ Keep your token here! It's safe now because we are blocking this file from uploading.
HF_TOKEN = os.getenv("HF_TOKEN")

HF_USERNAME = "ritvik360" 
repo_id = f"{HF_USERNAME}/nl2sql-bench"

api = HfApi(token=HF_TOKEN)

print(f"Creating/Checking Space: {repo_id}...")
api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

print("Uploading files... (This might take a few minutes)")
api.upload_folder(
    folder_path=".",
    repo_id=repo_id,
    repo_type="space",
    ignore_patterns=[
        ".git*", "custom_venv/*", "__pycache__/*", "*.pyc",
        "qwen-7b-coder*", "qwen-7b-nl2sql-merged/*",
        "*.jsonl", "*.json", "*.zip", "outputs/*",
        "data_factory/__pycache__/*",
        "deploy_space.py", ".env"  # <--- WE ARE NOW IGNORING THE SECRET FILES
    ]
)

print("\n✅ PUSHED SUCCESSFULLY!")
print(f"URL: https://huggingface.co/spaces/{repo_id}")