#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export IRIS_ADMIN_PIN="${IRIS_ADMIN_PIN:-12345}"
echo "Starting IRISGATE GUI (Admin PIN: $IRIS_ADMIN_PIN)..."
python3 gui.py --model iris_model.pt
