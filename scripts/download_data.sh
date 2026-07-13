#!/usr/bin/env bash
set -e

DATA_DIR="../seedmind-experiments/data"
mkdir -p "$DATA_DIR"

echo "Downloading Wikipedia sample..."
# TODO: replace with actual dataset source once finalized by the team
# curl -L -o "$DATA_DIR/wiki_sample_100MB.txt" <URL>

echo "Downloading BooksCorpus sample..."
# curl -L -o "$DATA_DIR/books_sample_1GB.txt" <URL>

echo "Done. Data placed in $DATA_DIR"