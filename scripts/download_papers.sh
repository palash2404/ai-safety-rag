#!/usr/bin/env bash
# Download the four AI safety papers from arXiv into data/papers/.
set -euo pipefail

DEST="$(cd "$(dirname "$0")/.." && pwd)/data/papers"
mkdir -p "$DEST"

IDS=(1606.06565 2212.08073 2401.05566 2412.14093)

for id in "${IDS[@]}"; do
  out="$DEST/$id.pdf"
  if [[ -s "$out" ]]; then
    echo "exists: $out"
    continue
  fi
  echo "downloading $id ..."
  curl -fsSL -A "ai-safety-rag/0.1" -o "$out" "https://arxiv.org/pdf/$id"
  sleep 3  # be polite to arXiv
done
echo "done: $(ls "$DEST"/*.pdf | wc -l | tr -d ' ') PDFs in $DEST"
