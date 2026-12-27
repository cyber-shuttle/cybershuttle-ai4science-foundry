#!/bin/bash
# Build the single-PDF submission from REPORT.md.
#   bash scripts/build_report.sh           final build; refuses if any MANUAL INPUT marker remains
#   bash scripts/build_report.sh --draft   builds anyway, for layout checks
# Needs pandoc and xelatex. Run from the experiment folder.
set -e
cd "$(dirname "$0")/.."
LEFT=$(grep -c "MANUAL INPUT" REPORT.md || true)
if [ "$LEFT" -gt 0 ] && [ "$1" != "--draft" ]; then
  echo "REPORT.md still has $LEFT MANUAL INPUT marker(s):" >&2
  grep -n "MANUAL INPUT" REPORT.md | cut -c1-110 >&2
  echo "Fill them in, or pass --draft for a non-final PDF." >&2
  exit 1
fi
OUT=report/Assignment5_Report.pdf
[ "$1" = "--draft" ] && OUT=report/Assignment5_Report_DRAFT.pdf
mkdir -p report
pandoc REPORT.md -o "$OUT" --pdf-engine=xelatex --resource-path=.
echo "Wrote $OUT"
