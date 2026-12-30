#!/usr/bin/env bash
# Prints "yes" if URL exists (HTTP 200) and "no" if it does not (404). Anything else is an
# error, so a registry outage never looks like "not published yet".
set -euo pipefail
status="$(curl -sSL --retry 3 -A palito-release -o /dev/null -w '%{http_code}' "$1")"
case "$status" in
    200) echo yes ;;
    404) echo no ;;
    *) echo "HTTP $status from $1" >&2; exit 1 ;;
esac
