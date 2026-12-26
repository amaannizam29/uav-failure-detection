FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# models/*.joblib is not in git, so train it here. Training in the image also
# keeps the pickle on the same scikit-learn version that loads it.
COPY ml/ ml/
COPY data/multi/ data/multi/
RUN python ml/train_multi.py

COPY dashboard/ dashboard/
USER nobody
CMD ["python", "dashboard/server.py"]
