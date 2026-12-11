FROM python:3.13-slim

ARG TORCH_CPU=false

EXPOSE 8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 dengine

WORKDIR /opt/app/dengine

COPY pyproject.toml setup.py* requirements.txt* ./

# Create minimal package stub so editable install succeeds and caches dependencies
RUN mkdir -p dengine && touch dengine/__init__.py \
    && if [ "$TORCH_CPU" = "true" ]; then \
        pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e .[serve]; \
    else \
        pip install --no-cache-dir -e .[serve]; \
    fi


RUN mkdir -p /opt/logs && chown -R dengine:dengine /opt/app /opt/logs
RUN chown -R dengine:dengine /opt/app
USER dengine

COPY . .

CMD ["dengine-serve"]
