FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- CRITICAL: Copy the data so vocab_size matches the trained model ---
COPY input.txt .

# Copy the code and the model
COPY gpt.py .
COPY app.py .
COPY gpt_model.pth .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]