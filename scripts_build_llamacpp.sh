#!/usr/bin/env bash
# Build llama.cpp (CPU is enough: we only need convert_hf_to_gguf.py and llama-quantize).
set -e
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
pip install -q -r requirements/requirements-convert_hf_to_gguf.txt
cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build build --config Release -j --target llama-quantize
ls build/bin/llama-quantize
