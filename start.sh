#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "${1:-}" = stop ]; then
    exec docker compose stop
fi
exec docker compose up --build -d --wait
