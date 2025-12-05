from huggingface_hub import HfApi

# Your Token
HF_TOKEN = "HIDDEN_TOKEN"

# The configuration content
readme_content = """---
title: My Shakespearean GPT
emoji: 🎭
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 4.19.2
app_file: app.py
pinned: false
---

# My Shakespearean GPT
This is a test deployment using Gradio.
"""

api = HfApi(token=HF_TOKEN)

print("Updating README.md to trigger the build...")

# create a temporary file locally
with open("README_temp.md", "w") as f:
    f.write(readme_content)

# Upload and overwrite the README on Hugging Face
api.upload_file(
    path_or_fileobj="README_temp.md",
    path_in_repo="README.md",
    repo_id="aakashXplorer/my-shakespearen-gpt",
    repo_type="space"
)

print("✅ README updated! The Space should start 'Building' in a few seconds.")
