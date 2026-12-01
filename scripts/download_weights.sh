#!/bin/sh
# Download LongCat-Video-Avatar 1.6 (4-bit MLX weights, ~27.5 GB) into archives/weights/.
# Resumable: run it again after an interruption.
set -eu
REPO=mlx-community/LongCat-Video-Avatar-1.6-q4
DEST="$(cd "$(dirname "$0")/.." && pwd)/archives/weights/LongCat-Video-Avatar-1.6-q4"
BASE="https://huggingface.co/$REPO/resolve/main"
mkdir -p "$DEST"
curl -sfL "https://huggingface.co/api/models/$REPO/tree/main?recursive=true" \
  | grep -o '"path":"[^"]*"' | sed 's/"path":"\(.*\)"/\1/' \
  | grep -E '(^|/)[^/.][^/]*\.[a-z]+$' > "$DEST/files.txt"   # files only (directories have no extension)
echo "$(wc -l < "$DEST/files.txt" | tr -d ' ') fichiers vers $DEST"
while read -r f; do
  mkdir -p "$DEST/$(dirname "$f")"
  echo "  $f"
  curl -fL -C - --retry 8 --retry-delay 5 -s -o "$DEST/$f" "$BASE/$f" || [ $? -eq 33 ]
done < "$DEST/files.txt"
echo "Terminé."
