FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    LLAMA_CTX=2048 \
    LLAMA_THREADS=4 \
    RATE_LIMIT_PER_MINUTE=20 \
    RATE_LIMIT_TOKENS_PER_DAY=20000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements.txt

COPY models/Dense_750M_ja_2k_instruct_v3-f16.gguf ./models/
COPY models/Dense_750M_ja_2k_instruct_v3-q8_0.gguf ./models/
COPY models/Dense_750M_ja_2k_instruct_v3-q4_k_m.gguf ./models/
COPY models/Dense_250M_ja_2k_instruct-f16.gguf ./models/
COPY models/Dense_250M_ja_2k_instruct-q8_0.gguf ./models/
COPY models/Dense_250M_ja_2k_instruct-q4_k_m.gguf ./models/
COPY app.py .
COPY static ./static

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
