from huggingface_hub import HfApi

# Initialize the API
api = HfApi()

# Replace this with your actual WRITE token (starts with hf_...)
HF_TOKEN = "hf_YOUR_TOKEN_HERE" 

print("Starting upload... this might take a minute depending on file size.")

api.upload_folder(
    folder_path="./model",                  # The local folder you want to upload
    repo_id="aakashXplorer/my-shakespearen-gpt",  # Your destination on HF
    repo_type="space",                      # IMPORTANT: You are uploading to a Space
    path_in_repo="model",                   # This creates a folder named "model" inside your Space
    token=HIDDEN_TOKEN

)

print("Upload complete! Check you Space's 'Files' tab.")