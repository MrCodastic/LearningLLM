import streamlit as st
import torch
# --- CRITICAL FIX: Import the model and functions from your gpt.py file ---
from gpt import GPTLanguageModel, decode, encode

# --- Load the Model ---
@st.cache_resource
def load_model():
    # We force CPU for the web app to save money/memory
    device = 'cpu' 
    
    # Initialize the architecture
    # (This works because GPTLanguageModel is now imported from gpt.py)
    model = GPTLanguageModel()
    
    # Load the trained weights
    # map_location='cpu' ensures it loads even if you trained on GPU
    try:
        model.load_state_dict(torch.load('gpt_model.pth', map_location=device))
    except FileNotFoundError:
        st.error("Could not find gpt_model.pth. Did you train the model?")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None
        
    model.to(device)
    model.eval() # Turn off Dropout (Verification Mode)
    return model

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
    
    if model:
        # Context formatting
        context_text = f"\nUser: {prompt}\nAI:" 
        
        # We must wrap the encode in a list [ ] to make it a batch
        context = torch.tensor([encode(context_text)], dtype=torch.long)
        
        # Generate
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            with st.spinner("Thinking..."):
                # Generate 100 new tokens
                generated_idx = model.generate(context, max_new_tokens=100)
                
                # Decode only the NEW tokens
                full_response = decode(generated_idx[0].tolist())
                
                # Extract the AI part (remove the User prompt from the start)
                # We simply take everything after the "AI:" prompt
                if "AI:" in full_response:
                    ai_response = full_response.split("AI:")[-1]
                else:
                    ai_response = full_response
            
            message_placeholder.markdown(ai_response)
        
        st.session_state.messages.append({"role": "assistant", "content": ai_response})