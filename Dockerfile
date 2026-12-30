FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user .streamlit/ ./.streamlit/
COPY --chown=user:user src/ ./src/
COPY --chown=user:user ui/ ./ui/
COPY --chown=user:user data/eval/ ./data/eval/
COPY --chown=user:user start.sh ./start.sh

RUN mkdir -p data/raw data/parsed data/qdrant_db \
    && chown -R user:user /app/data \
    && chmod +x /app/start.sh

USER user

EXPOSE 7860

CMD ["./start.sh"]
