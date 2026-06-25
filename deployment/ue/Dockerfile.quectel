FROM python:3.10-slim

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    iproute2 \
    iputils-ping \
    net-tools \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Poetry
RUN pip install --no-cache-dir poetry

WORKDIR /app

# Copy dependencies from toml
COPY pyproject.toml ./

# Avoid virtual environment
RUN poetry config virtualenvs.create false

# Install dependencies
RUN poetry install --no-root

# Copy all project
COPY . .

# Allow executables
RUN chmod +x /app/quectel-CM/quectel-CM

# Shell by default
CMD ["bash"]