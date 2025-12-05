import streamlit as st
import torch
import torch.nn as nn
from torch.nn import functional as F
# Import your model definition explicitly or copy the class here
# For this example, assume you paste the GPTLanguageModel class and dependencies here
# (Paste the Head, MultiHeadAttention, FeedForward, Block, and GPTLanguageModel classes from Phase 3 here)

# --- Load the Model ---
@st.cache_resource # This keeps the model in memory so it doesn't reload on every click
def load_model():
    device = 'cpu' # Run on CPU for the web app (cheaper/easier deployment)
    model = GPTLanguageModel()
    # Load the trained weights
    model.load_state_dict(torch.load('gpt_model.pth', map_location=device))
    model.to(device)
    model.eval() # Set to evaluation mode
    return model

# --- Helper Functions ---
def decode(l):
    # Recreate your simple decoder here (or load pickle file of mappings)
    # For now, we assume standard ASCII for simplicity if you didn't save mappings
    return ''.join([chr(i) for i in l])

def encode(s):
    return [ord(c) for c in s] # Simple ASCII encoding for demo

# --- The Web Interface ---
st.title("🧠 My Custom GPT")
st.write("I built this LLM from scratch. Talk to it!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What is on your mind?"):
    # 1. Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Generate Response
    model = load_model()
    
    # Context formatting: Make it look like a script to the model
    # "User: Hello\nAI:"
    context_text = f"User: {prompt}\nAI:" 
    context = torch.tensor([encode(context_text)], dtype=torch.long)
    
    # Generate
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        # We generate 100 new tokens
        generated_idx = model.generate(context, max_new_tokens=100)
        # Decode only the NEW tokens (exclude the input context)
        full_response = decode(generated_idx[0].tolist())
        # Strip the input prompt from the output to show only the AI's reply
        ai_response = full_response[len(context_text):]
        
        message_placeholder.markdown(ai_response)
    
    st.session_state.messages.append({"role": "assistant", "content": ai_response})

    