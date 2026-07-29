# Use official lightweight Python image
FROM python:3.9-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set workspace
WORKDIR /app

# Install system dependencies if any are needed (e.g., git/build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN python -c "with open('requirements.txt') as f: lines = f.readlines(); filtered = [l for l in lines if not any(pkg in l.lower() for pkg in ['xgboost', 'lightgbm', 'notebook', 'ipykernel'])]; f_out = open('requirements-deploy.txt', 'w'); f_out.writelines(filtered); f_out.close()" \
    && pip install --no-cache-dir -r requirements-deploy.txt

# Copy application source code and models
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/
COPY app.py .

# Expose Streamlit port
EXPOSE 8501

# Run the Streamlit dashboard
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
