#!/bin/sh
set -eu
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null 2>&1; then
  exec sha256sum -c SHA256SUMS
fi
exec shasum -a 256 -c SHA256SUMS
