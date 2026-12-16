#!/usr/bin/env bash
# Reproduce results/ from scratch. Needs a free-tier GEMINI_API_KEY in the environment, or
# ENV_FILE=path/to/.env to have recallgraph read it (the key is never written anywhere).
# Every LLM response is cached under data/cache, so a rerun after a quota stop resumes.
# If IPv6 connections stall on your network, export RECALLGRAPH_IPV4=1.
set -euo pipefail
ENV=()
[[ -n "${ENV_FILE:-}" ]] && ENV=(--env-file "$ENV_FILE")
EMBEDDER="${EMBEDDER:-onnx}"   # the reported results use onnx; "ollama" has its own cache and is unchecked
SLICES=(dev:30 test:150)

mkdir -p data/raw results
[[ -f data/raw/longmemeval_s_cleaned.json ]] || curl -L -o data/raw/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
[[ -f data/lme/questions.jsonl ]] || recallgraph ingest data/raw/longmemeval_s_cleaned.json

recallgraph embed "${SLICES[@]}" --embedder "$EMBEDDER"
recallgraph ${ENV[@]+"${ENV[@]}"} extract "${SLICES[@]}"

# Graph-arm caps and the hybrid+userboost factor are tuned on dev only, then frozen for test.
recallgraph tune dev:30 --embedder "$EMBEDDER" --out results/tuning_dev.json
recallgraph tune-boost dev:30 --embedder "$EMBEDDER" --out results/userboost_dev.json
TUNED=(--params results/tuning_dev.json --user-boost results/userboost_dev.json)
recallgraph eval retrieval test:150 --embedder "$EMBEDDER" "${TUNED[@]}" --ablations --out results/retrieval_test.json
recallgraph eval retrieval dev:30 --embedder "$EMBEDDER" "${TUNED[@]}" --out results/retrieval_dev.json

# Judge agreement on labels known by construction (dev questions), then QA on the test slice.
recallgraph ${ENV[@]+"${ENV[@]}"} calibrate dev --pairs 23 --out results/judge_calibration.json
recallgraph ${ENV[@]+"${ENV[@]}"} eval qa test:150 --types knowledge-update,temporal-reasoning --embedder "$EMBEDDER" \
  "${TUNED[@]}" --arms dense,hybrid,hybrid+userboost,graph --out results/qa_test.json

# Data, split and run facts quoted in the README, and the judge audit sheet for hand grading.
recallgraph audit --embedder "$EMBEDDER"

# Optional: the dense arm against a stock LlamaIndex retriever (pip install -e ".[llamaindex]").
recallgraph crosscheck test:150 dev:30 --embedder "$EMBEDDER" --out results/llamaindex_crosscheck.json
