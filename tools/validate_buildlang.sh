#!/usr/bin/env bash
# Check .bl files against the real buildLang parser.
# Usage: tools/validate_buildlang.sh /path/to/buildLang file1.bl [file2.bl ...]
set -euo pipefail
BL="$1"; shift
HERE="$(cd "$(dirname "$0")" && pwd)"
cp "$HERE/validate_bl.ts" "$BL/validate_bl.ts"
(cd "$BL" && tsc validate_bl.ts --downlevelIteration --skipLibCheck --module commonjs --types node >/dev/null 2>&1 || tsc validate_bl.ts --downlevelIteration --skipLibCheck --module commonjs >/dev/null 2>&1 || true)
if [ ! -f "$BL/validate_bl.js" ]; then echo "could not compile buildLang (is tsc installed? run npm install in $BL)"; exit 2; fi
node "$BL/validate_bl.js" "$@"
