from huggingface_hub import HfApi

# Your Token
HF_TOKEN = "HIDDEN_TOKEN"

api = HfApi(token=HF_TOKEN)

print("Uploading app.py and requirements.txt...")

# Upload app.py
api.upload_file(
    path_or_fileobj="app.py",
    path_in_repo="app.py",
    repo_id="aakashXplorer/my-shakespearen-gpt",
    repo_type="space"
)

# Upload requirements.txt
api.upload_file(
    path_or_fileobj="requirements.txt",
    path_in_repo="requirements.txt",
    repo_id="aakashXplorer/my-shakespearen-gpt",
    repo_type="space"
)

print("✅ Deployment files uploaded! Check your Space URL.")