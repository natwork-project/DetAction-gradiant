FROM python:3.10.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    curl \
    libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN curl -sSL https://install.python-poetry.org | python3 - --version 1.8.4

ENV PATH="/root/.local/bin:$PATH"
COPY pyproject.toml poetry.lock /app/
WORKDIR /app
RUN poetry config virtualenvs.in-project true
RUN poetry install --no-dev --no-interaction
COPY . /app
EXPOSE 8000

CMD ["bash", "-c", "source $(poetry env info --path)/bin/activate && exec bash"]