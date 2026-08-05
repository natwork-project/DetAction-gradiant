FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y docker.io && \
    pip install --no-cache-dir pyzmq && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY reaction.py .

CMD ["python3","-u", "reaction.py"]