from huggingface_hub import HfApi

# Your Token
HF_TOKEN = "HIDDEN_TOKEN"
REPO_ID = "aakashXplorer/my-shakespearen-gpt"

# 1. DEFINE NEW REQUIREMENTS
requirements_content = """
gradio
torch
transformers
"""

# 2. DEFINE NEW APP CODE (Loads your model!)
app_content = """
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Point to the local folder where you uploaded your files
model_path = "./model" 

print(f"Loading model from {model_path}...")

try:
    # Load Model and Tokenizer
    # We use 'cpu' because Spaces Free tier uses CPU. 
    # If you have a GPU space, change device_map to "auto"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    raise e

def generate_text(prompt, max_length=100, temperature=0.7):
    # Prepare input
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Generate
    with torch.no_grad():
        output_sequences = model.generate(
            input_ids=inputs["input_ids"],
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode output
    generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
    return generated_text

# Create Interface
demo = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(label="Enter your prompt", placeholder="To be, or not to be..."),
        gr.Slider(minimum=10, maximum=200, value=50, label="Max Length"),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.7, label="Temperature (Creativity)")
    ],
    outputs="text",
    title="My Shakespearean GPT",
    description="Enter a prompt and let the model complete it in Shakespearean style."
)

demo.launch()
"""

api = HfApi(token=HF_TOKEN)

print("Updating requirements.txt...")
# Write temporary file
with open("requirements.txt", "w") as f:
    f.write(requirements_content)

# Upload requirements
api.upload_file(
    path_or_fileobj="requirements.txt",
    path_in_repo="requirements.txt",
    repo_id=REPO_ID,
    repo_type="space"
)

print("Updating app.py...")
# Write temporary file
with open("app.py", "w") as f:
    f.write(app_content)

# Upload app
api.upload_file(
    path_or_fileobj="app.py",
    path_in_repo="app.py",
    repo_id=REPO_ID,
    repo_type="space"
)

print("✅ Updates pushed! Go check the 'Logs' tab in your Space.")