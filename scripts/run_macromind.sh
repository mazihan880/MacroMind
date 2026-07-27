#!/usr/bin/env bash
set -euo pipefail

: "${MACROMIND_INTEGRATION:?set MACROMIND_INTEGRATION to MODULE:FACTORY}"

exec macromind-llm \
  --integration "$MACROMIND_INTEGRATION" \
  "$@"
