import os
import json
from huggingface_hub import HfApi

# Your Token
HF_TOKEN = "HIDDEN_TOKEN"
REPO_ID = "aakashXplorer/my-shakespearen-gpt"
LOCAL_MODEL_PATH = "./model"

api = HfApi(token=HF_TOKEN)

# 1. Check if config.json exists locally
config_path = os.path.join(LOCAL_MODEL_PATH, "config.json")

if not os.path.exists(config_path):
    print(f"⚠️  config.json not found in {LOCAL_MODEL_PATH}!")
    print("Creating a default GPT-2 config (assuming standard Shakespeare architecture)...")
    
    # Standard GPT-2 Small config
    # If you changed n_layer or n_head during training, YOU MUST EDIT THIS.
    default_config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": 50257,
        "n_positions": 1024,
        "n_ctx": 1024,
        "n_embd": 768,
        "n_layer": 12,
        "n_head": 12,
        "activation_function": "gelu_new",
        "resid_pdrop": 0.1,
        "embd_pdrop": 0.1,
        "attn_pdrop": 0.1,
        "layer_norm_epsilon": 1e-05,
        "initializer_range": 0.02,
        "bos_token_id": 50256,
        "eos_token_id": 50256
    }
    
    # Write it to the local folder so we have it
    with open(config_path, "w") as f:
        json.dump(default_config, f, indent=2)
    print(f"✅ Created default {config_path}")

# 2. Upload the config file
print(f"Uploading config.json to {REPO_ID}...")
api.upload_file(
    path_or_fileobj=config_path,
    path_in_repo="model/config.json", # Important: putting it INSIDE the model folder
    repo_id=REPO_ID,
    repo_type="space"
)

# 3. Also upload generation_config.json if it's missing (helps with generation)
gen_config_path = os.path.join(LOCAL_MODEL_PATH, "generation_config.json")
if not os.path.exists(gen_config_path):
    gen_config = {
        "bos_token_id": 50256,
        "eos_token_id": 50256,
        "do_sample": True,
        "max_length": 50,
        "temperature": 0.7
    }
    with open(gen_config_path, "w") as f:
        json.dump(gen_config, f, indent=2)

print(f"Uploading generation_config.json...")
api.upload_file(
    path_or_fileobj=gen_config_path,
    path_in_repo="model/generation_config.json",
    repo_id=REPO_ID,
    repo_type="space"
)

print("✅ Fix complete! Check your Space logs in 1 minute.")
