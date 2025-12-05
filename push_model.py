from huggingface_hub import HfApi

# ✅ Added quotes around the token
HF_TOKEN = "HIDDEN_TOKEN"

print("Authenticating...")
api = HfApi(token=HF_TOKEN)

print("Uploading folder... (This handles large files automatically)")
api.upload_folder(
    folder_path="./model",                      
    repo_id="aakashXplorer/my-shakespearen-gpt", 
    repo_type="space",                          
    path_in_repo="model"                        
)

print("✅ Upload success!")