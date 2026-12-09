#!/usr/bin/env bash
set -e

# If the images need to be rebuilt, uncoment the following line;
docker compose build etl backend

docker compose up -d --build mlflow
docker compose run --rm etl

# Simple test run;
# docker compose run --rm backend

# Full run w/ better parameters;
# docker compose run --rm backend edumetric-kdd \
#   --n-clusters 5 \
#   --tune --n-trials 25 \
#   --cv-splits 5 \
#   --device "CUDA" \
#   --random-state 42 \
#   --save-to-db

# Run 'clustering only' comparison;
docker compose run --rm backend edumetric-kdd \
  --n-clusters 5 \
  --mode clustering-only \
  --device "CUDA" \
  --random-state 42

# Repeat experiment N times with random seeds and report mean +/- std:
# docker compose run --rm backend edumetric-kdd \
#   --n-clusters 5 \
#   --n-repeats 5 \
#   --device "CUDA"

# Full run w/ seed repetition;
# docker compose run --rm backend edumetric-kdd \
#   --n-clusters 5 \
#   --n-repeats 5 \
#   --tune --n-trials 25 \
#   --cv-splits 5 \
#   --device "CUDA" \
#   --save-to-db

docker compose down