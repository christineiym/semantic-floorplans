#!/usr/bin/env bash
# Show training / prediction progress and whether anything has failed.
#   ./status.sh            once
#   watch -n 60 ./status.sh   refresh every minute (Ctrl-C to leave)
cd "$(dirname "$0")"
exec .venv/bin/python status.py "$@"
