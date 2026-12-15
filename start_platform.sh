#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "============================================================"
echo "  BipedalWalker RL Local Testing & Visualization Platform"
echo "  Starting server at http://127.0.0.1:8765 ..."
echo "============================================================"
python3 platform_app.py --port 8765
