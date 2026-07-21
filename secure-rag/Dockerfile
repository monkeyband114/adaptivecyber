# CPU-only image for the secure-rag API. The ilrs-engine backend is mounted at
# runtime (see docker-compose.yml), so it is not copied in here.
FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal; faiss-cpu and torch wheels are self-contained.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5001
CMD ["python", "-m", "api.app"]
