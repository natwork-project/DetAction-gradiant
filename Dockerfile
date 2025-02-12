FROM nvidia/cuda:12.1.0-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get -y upgrade && \
    apt-get -y dist-upgrade && \
    apt-get -y autoremove && \
    apt-get -y install git && \
    apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    cmake \
    libopenblas-dev \ 
    libomp-dev \
    git \
    libpq-dev && \
    rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y \
    python3.10 \
    python3.10-distutils \
    python3.10-venv \
    python3-pip \
    && apt-get clean

# Install Poetry
RUN curl -sSL https://install.python-poetry.org | python3 - --version 1.8.4

ENV PATH="/root/.local/bin:$PATH"
COPY pyproject.toml /app/
WORKDIR /app
RUN poetry config virtualenvs.in-project true
RUN poetry install --no-dev --no-interaction

EXPOSE 8000

CMD ["bash", "-c", "source $(poetry env info --path)/bin/activate && exec bash"]