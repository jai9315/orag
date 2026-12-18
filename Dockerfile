FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt
COPY . .
RUN mkdir -p uploads vectordb
ENV DEPLOY_MODE=cloud PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
