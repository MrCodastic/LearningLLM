
import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Paths
model_path = "./model" 

print(f"Loading model from {model_path}...")

try:
    # --- THE FIX ---
    # 1. Try to load the standard GPT-2 tokenizer from Hugging Face directly
    # This solves the "vocab_file is None" error because it downloads the missing files.
    print("Loading standard GPT-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # 2. Load YOUR custom model weights
    print("Loading your custom model weights...")
    model = AutoModelForCausalLM.from_pretrained(model_path)
    
    # Ensure the model knows the pad token (GPT-2 doesn't have one by default)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
    
    print("✅ Model and Tokenizer loaded successfully!")

except Exception as e:
    print(f"❌ Error loading model: {e}")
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
