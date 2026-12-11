#!/bin/bash
set -euo pipefail
umask 022

source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
target=${1:?Specify a new absolute version directory}
weights=${2:-}
[[ "$target" == /* && ! -e "$target" && ! -L "$target" && "$(uname -m)" == x86_64 ]]
mkdir -- "$target"
trap 'printf "Incomplete E5 stage retained at %s\n" "$target" >&2' ERR
mkdir -- "$target/model"
install -m 0644 "$source_dir/e5_server.py" "$target/e5_server.py"
if [[ -n "$weights" ]]; then
    install -m 0644 "$weights/model_uint8.onnx" "$weights/tokenizer.json" "$target/model/"
else
    base=https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78
    curl -q --proto =https --proto-redir =https -fsSL --limit-rate 4M --max-time 120 \
        "$base/onnx/model_uint8.onnx" -o "$target/model/model_uint8.onnx"
    curl -q --proto =https --proto-redir =https -fsSL --limit-rate 4M --max-time 45 \
        "$base/tokenizer.json" -o "$target/model/tokenizer.json"
fi
(
    cd "$target/model"
    sha256sum -c <<'DIGESTS'
ee13574a23e4384619a172d4c0c8c6b825528fde30258c56130d5e3efcc9c8f1  model_uint8.onnx
0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39  tokenizer.json
DIGESTS
)
/usr/bin/python3.12 -I -m venv "$target/venv"
timeout 180 nice -n 15 "$target/venv/bin/python" -I -m pip --isolated install \
    --index-url https://pypi.org/simple --only-binary :all: --require-hashes --no-cache-dir \
    -r "$source_dir/requirements-linux-x86_64-py312.txt"
"$target/venv/bin/python" -I -m pip --isolated check
touch "$target/staged"
