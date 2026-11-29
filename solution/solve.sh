#!/usr/bin/env bash
# Installs the reference sector tool into /app. It is run through the same command line and the
# same checks as any other submission. Expected result on the full suite: every case passes,
# reward 1.0 with valid = 1 and the input-integrity gate passed.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
rm -rf /app/sector_lib
cp -r "$here/sector_lib" /app/sector_lib
cp "$here/sector.py" /app/sector.py
chmod 755 /app/sector.py
chmod -R a+rX /app/sector_lib
