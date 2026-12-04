FROM python:3.12-slim AS tracking
WORKDIR /mlflow
RUN pip install --no-cache-dir mlflow==3.11.1

FROM python:3.12-slim AS dashboard
WORKDIR /app
COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt
COPY dashboard.py .
CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]

FROM python:3.12-slim AS backend
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py batch_predict.py inference.py load_inputs.py monitor.py quality.py synthetic.py tracking.py ./
CMD ["python", "-u", "batch_predict.py", "--schedule"]
