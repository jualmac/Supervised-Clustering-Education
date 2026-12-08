#!/usr/bin/env bash
set -e

# If the imagens need to be rebuilt, uncoment the following line;
# docker compose build etl backend

docker compose up -d --build mlflow
docker compose run --rm etl

# Add arguments here if needed, e.g. edumetric-kdd --tune --n-trials 15 --save-to-db
docker compose run --rm backend
docker compose down