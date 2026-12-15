# Hugging Face Spaces (Docker SDK) image: serves the demo on port 7860.
# Replay mode needs no secrets. Add GEMINI_API_KEY as a Space secret to switch to live mode.
FROM node:20-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    RECALLGRAPH_CACHE=/tmp/recallgraph-cache \
    RECALLGRAPH_MODELS=/app/data/models/minilm
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e .
# Warm the tokenizer and the embedding model (used in live mode for new questions) at build time.
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" && \
    python -c "from pathlib import Path; from recallgraph.embed import ensure_onnx_model; ensure_onnx_model(Path('/app/data/models/minilm'))"
COPY demo ./demo
COPY --from=web /web/dist ./web/dist
RUN chown -R user:user /app
USER user
EXPOSE 7860
CMD ["recallgraph", "serve", "--host", "0.0.0.0", "--port", "7860"]
