#!/bin/sh
# serve  : download what the active config needs (first start only), then run the server
# ingest : chunk, scan and index the KB (writes /app/data/index and the quarantine report)
# other  : run the given command
set -e
case "$1" in
  serve)
    python scripts/download_models.py
    exec python -m voiceagent.server
    ;;
  ingest)
    python scripts/download_models.py
    exec python -m voiceagent.rag.ingest
    ;;
  *)
    exec "$@"
    ;;
esac
