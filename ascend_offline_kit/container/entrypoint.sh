#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
. /opt/ascend-kit/env.sh

if [ "$#" -eq 0 ]; then
  exec bash
fi
exec "$@"
