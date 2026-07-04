FROM python:3.12-slim

# libglib нужен opencv-headless; deb.debian.org из РФ бывает недоступен — зеркало Яндекса
RUN sed -i 's|deb.debian.org|mirror.yandex.ru|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY src ./src
COPY web ./web
COPY assets ./assets
COPY app.py .
COPY checkpoints/seg_best.pt checkpoints/talc_final.pt ./checkpoints/

# на CPU: не даём torch плодить потоки сверх разумного
ENV OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
