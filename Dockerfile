FROM python:3.13-slim

ARG TORCH_CPU=false

EXPOSE 8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 dengine

WORKDIR /opt/app/dengine

COPY pyproject.toml setup.py* requirements.txt* ./

RUN mkdir -p dengine && touch dengine/__init__.py \
    && if [ "$TORCH_CPU" = "true" ]; then \
        pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
            ".[serve]"; \
    else \
        pip install --no-cache-dir \
            ".[serve]"; \
    fi

COPY . /opt/dengine

RUN pip install --no-cache-dir --no-deps --force-reinstall /opt/dengine

RUN mkdir -p /opt/app/dengine/logs && chown -R dengine:dengine /opt/app
USER dengine

CMD ["dengine-serve"]
