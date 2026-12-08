FROM python:3.12-slim

WORKDIR /app

# Install system dependencies needed for building/running Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (keeps image smaller & faster) then requirements
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . .
COPY data/aranca_profile.json data/competitors.json /app/seed_data/

# Create writable directories for SQLite and Hugging Face model cache
RUN mkdir -p /app/data /data /app/cache /app/logs && chmod -R 777 /app /data
ENV HF_HOME=/app/cache
ENV DB_PATH=/data/intel.db
ENV ARANCA_PROFILE_PATH=/app/seed_data/aranca_profile.json
ENV COMPETITORS_PATH=/app/seed_data/competitors.json

EXPOSE 7860

CMD ["sh", "-c", "exec gunicorn app:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --timeout 120"]