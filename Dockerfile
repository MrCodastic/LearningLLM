# 1. Use a lightweight Python base image
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy dependencies list and install them
# (We create this file in the next step)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy your app code and the trained model
COPY app.py .
COPY gpt_model.pth .

# 5. Expose the port Streamlit runs on
EXPOSE 8501

# 6. Command to run the app
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]