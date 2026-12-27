FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY ui/ ./ui/
COPY data/eval/ablation_summary.md ./data/eval/ablation_summary.md

EXPOSE 8000 8501

# Default: run FastAPI backend (override CMD to run Streamlit on port 8501:
#   streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
