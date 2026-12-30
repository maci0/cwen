#!/usr/bin/env bash
# One-command installer for cwen: clones (if needed), installs uv + .venv,
# builds ./cwen (auto-detecting AVX-512 VNNI vs AVX2), downloads the pinned
# Qwen3.8-27B Q4_0 GGUF, and repacks the CWENR v5 sidecar.
set -euo pipefail

REPO_URL="${CWEN_REPO:-https://github.com/maci0/cwen.git}"
INSTALL_DIR="${CWEN_DIR:-cwen}"
FETCH_MODEL=1
DO_REPACK=1

usage() {
  cat <<'EOF'
Usage: install.sh [--dir DIR] [--no-model] [--no-repack] [-h|--help]

  --dir DIR     Clone directory when run outside a cwen checkout (default: ./cwen)
  --no-model    Skip downloading the 15 GiB GGUF weights (also skips repack)
  --no-repack   Skip building the CWENR v5 sidecar after download
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)
      [[ $# -ge 2 ]] || { echo "cwen: --dir requires an argument" >&2; exit 2; }
      INSTALL_DIR="$2"
      shift 2
      ;;
    --no-model)
      FETCH_MODEL=0
      DO_REPACK=0
      shift
      ;;
    --no-repack)
      DO_REPACK=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "cwen: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "cwen: required tool '$1' not found on PATH; install it and retry" >&2
    exit 1
  }
}

need_cmd gcc
need_cmd make

if [[ -f cwen.c && -f Makefile && -f tools/download.sh ]]; then
  ROOT="$(pwd)"
else
  need_cmd git
  if [[ -d "$INSTALL_DIR/.git" ]]; then
    ROOT="$(cd "$INSTALL_DIR" && pwd)"
  else
    git clone "$REPO_URL" "$INSTALL_DIR"
    ROOT="$(cd "$INSTALL_DIR" && pwd)"
  fi
fi

cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  need_cmd curl
  echo "cwen: installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  need_cmd uv
fi

echo "cwen: setting up .venv..."
make setup

AVX512_FLAG="${CWEN_AVX512:-auto}"
if [[ "$AVX512_FLAG" == "auto" ]]; then
  if [[ -r /proc/cpuinfo ]] && grep -qw avx512_vnni /proc/cpuinfo; then
    AVX512_FLAG=1
  else
    AVX512_FLAG=0
  fi
fi

if [[ "$AVX512_FLAG" == "1" ]]; then
  echo "cwen: building ./cwen (AVX-512 VNNI)..."
  make AVX512=1
else
  echo "cwen: building ./cwen (AVX2)..."
  make
fi

mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/cwen" "$HOME/.local/bin/cwen"

if [[ "$FETCH_MODEL" -eq 1 ]]; then
  echo "cwen: downloading pinned Qwen3.8-27B Q4_0 GGUF (~15 GiB)..."
  tools/download.sh
  if [[ "$DO_REPACK" -eq 1 && ! -f model/Qwen3.8-27B-Q4_0.cwenr ]]; then
    echo "cwen: repacking CWENR v5 sidecar..."
    make repack
  fi
fi

cat <<'EOF'

cwen is ready (linked at ~/.local/bin/cwen). Run your first prompt:
  .venv/bin/python tools/tok.py "Hello" -o prompt.ids --chat
  ./cwen model/Qwen3.8-27B-Q4_0.gguf prompt.ids 64
  ./cwen update --check
EOF
