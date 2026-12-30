FROM python:3.11-slim

WORKDIR /app

# Install lean ML & FastAPI dependencies first for Docker layer caching
COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Copy only backend API, ML pipeline, trained models, dataset, and reports
COPY api ./api
COPY src ./src
COPY models ./models
COPY data ./data
COPY reports ./reports

# Hugging Face Spaces exposes port 7860 by default
EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
