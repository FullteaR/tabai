#!/bin/sh
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$here/.results"
(cd "$here/lean" && lake build) || exit 1
python -m pytest -q -p no:cacheprovider --junitxml="$here/.results/junit.xml" "$here"
status=$?
(cd "$here/lean" && lake env lean Report.lean) > "$here/.results/axioms.jsonl" || exit 1
python "$here/report.py" "$here/.results/axioms.jsonl" "$here/.results/junit.xml" "$@" || status=1
exit $status
