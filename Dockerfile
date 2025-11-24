FROM python:3.10-slim

# Install system dependencies for native libraries (like XGBoost, TensorFlow, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 \
  && rm -rf /var/lib/apt/lists/*

# Python runtime behavior
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Workdir inside the container
WORKDIR /app

# Install Python dependencies (using requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your app
COPY . .

# Expose the application port (8080 inside the container)
EXPOSE 8080

# Start the application using Gunicorn
CMD ["gunicorn", "-b", "0.0.0.0:8080", "app:app", "--workers", "4", "--threads", "4", "--timeout", "120"]
