FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-san tesseract-ocr-hin poppler-utils \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sanskritrag ./sanskritrag
COPY web ./web
COPY data ./data
COPY eval ./eval
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
EXPOSE 8000
CMD ["python", "-m", "sanskritrag", "serve", "--host", "0.0.0.0", "--port", "8000"]
