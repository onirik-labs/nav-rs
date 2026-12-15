#!/usr/bin/env bash
# Disclosure gate: exits 1 when the tree carries anything that belongs to a deployment rather
# than to this library.
#
# Two sets of patterns:
# - Generic classes, below: addresses and home paths, emails, dates and epoch stamps, issue
#   numbers, draft markers, changelog and incident wording, field measurements, test campaign
#   counts, timing and before/after figures, provenance notes.
# - Optional extra patterns kept outside the tree, read from $NAV_RS_DENYLIST, else from
#   `.git/info/denylist`. Same format as below, one `class|regex` per line, `#` starts a comment.
#   CI writes them from the DENYLIST_PATTERNS secret. They also scan this script.
#
# Case-insensitive, over every file except target/, .git/ and .venv/. Build artifacts outside
# those (compiled extensions, Python caches) fail too: they embed absolute build paths. Release
# archives come from `git archive`, never from a copy of the working directory.
#
# Usage: scripts/denylist.sh [--strict] [--history]
#   --strict   fail (exit 2) when no extra list is found, rather than run the generic set only
#   --history  also scan every commit reachable from any ref, not only the working tree
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

strict=0
history=0
for arg in "$@"; do
  case "$arg" in
    --strict) strict=1 ;;
    --history) history=1 ;;
    *) echo "usage: scripts/denylist.sh [--strict] [--history]" >&2; exit 2 ;;
  esac
done

# class|extended regex
generic=(
  'address or home path|\b192\.168\.|\b10\.[0-9]+\.[0-9]+\.[0-9]+\b|\b172\.(1[6-9]|2[0-9]|3[01])\.[0-9]+\.[0-9]+\b|\b100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+\b|/home/|/Users/|\.cargo/registry'
  'email address|[a-z0-9._%+-]+@[a-z0-9-]+\.[a-z0-9.-]*[a-z]{2,}'
  'dated note|\b20[0-9]{2}-[01][0-9]-[0-3][0-9]|\b(at|the) [0-2]?[0-9]:[0-5][0-9]\b'
  'issue or PR number|\bPR ?#?[0-9]+|\b(issue|pull|pr) ?#[0-9]+|(^|[^[])#[0-9]{2,}\b|\b(commit|regression|fixed in|reverted?) [0-9a-f]{7,12}\b'
  'draft marker|TODO\(verify\)|<repository url>|when this [a-z]+ was (authored|written)'
  'changelog or incident|\bused to (be|stay|drive|give|hold|run|produce)\b|\bthe old (code|gate|model|rule|clamp|version)\b|\bonce found\b|before its fix|\bat tuning\b|\bfirst version\b|no longer does|deliberate reversal|\breproduced:|the regression this pins|\bthe bug the\b|\bas before the\b|\bas they always did\b'
  'field measurement|\bmeasured on an? [a-z]+ (base|robot|board|machine)\b|\bin one (measurement|indoor)\b|[0-9]+(th)? percentile|\bon this (machine|build)\b|\btarget cpu\b|\bat the median\b'
  'provenance|lifted from|downstream consumer|\brepin\b'
  'dated epoch stamp|\b1_?(7[5-9]|8[0-9])[0-9]_?[0-9]{3}_?[0-9]{3}_?[0-9]{3}'
  'test campaign record|\b[0-9]+-run sweep\b|\b[0-9]+ (over|of) [0-9]+ (sweep )?runs\b'
  'before/after figures|[0-9]\.[0-9]+(/[0-9.]+)* ?(->|→) ?[0-9]+\.[0-9]+'
  'timing note|\b[0-9.]+ (of|to) [0-9.]+ ms\b|\b[0-9.]+ ms (on|of) [0-9]+ x [0-9]+|\btook [0-9.]+ (to [0-9.]+ )?m?s\b|\b[0-9.]+ ms without\b'
  'measured figure|was measured at|\bmeasurement (that|behind)\b|\b[0-9.]+x every\b|\brealistic ~?[0-9]'
  'logged run figures|\b[0-9]+\.[0-9]+ of [0-9]+\.[0-9]+ m\b'
)

private=()
list="${NAV_RS_DENYLIST:-$root/.git/info/denylist}"
if [ -f "$list" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in '' | '#'*) continue ;; esac
    private+=("$line")
  done <"$list"
elif [ -n "${NAV_RS_DENYLIST:-}" ] || [ "$strict" -eq 1 ]; then
  echo "denylist: no extra list at $list" >&2
  exit 2
fi

fail=0

# Hits a class allows, by class name: a release heading in CHANGELOG.md,
# `## [X.Y.Z] - YYYY-MM-DD`, is the one date the tree carries.
declare -A allow=(
  # Release headings in the changelog, and the MCP protocol version (MCP names versions by date).
  ["dated note"]='(^\./|:)CHANGELOG\.md:[0-9]+:## \[[0-9]+\.[0-9]+\.[0-9]+\] - 20[0-9]{2}-[01][0-9]-[0-3][0-9]$|(^\./|:)crates/nav-py/tests/test_mcp\.py:[0-9]+:PROTOCOL = "20[0-9]{2}-[01][0-9]-[0-3][0-9]"$'
)

# scan <class> <regex> <self: 0 excludes this script, 1 includes it>
scan() {
  local class="$1" regex="$2" self="$3" status=0 hits
  local excl=(--exclude-dir=target --exclude-dir=.git --exclude-dir=.venv)
  [ "$self" -eq 1 ] || excl+=(--exclude=denylist.sh)
  hits="$(grep -rnIiE "$regex" . "${excl[@]}")" || status=$?
  report "$class" "$status" "$hits" "${allow[$class]:-}"
  if [ "$history" -eq 1 ]; then
    status=0
    # shellcheck disable=SC2046
    hits="$(git grep -nIiE "$regex" $(git rev-list --all) -- . ':!target' \
      $([ "$self" -eq 1 ] || echo ':!scripts/denylist.sh'))" || status=$?
    report "$class (history)" "$status" "$hits" "${allow[$class]:-}"
  fi
}

# report <class> <grep status> <hits> <allowed hits regex, may be empty>
report() {
  local class="$1" status="$2" hits="$3" allowed="$4"
  if [ "$status" -eq 0 ] && [ -n "$allowed" ]; then
    hits="$(printf '%s\n' "$hits" | grep -vE "$allowed")" || status=1
  fi
  if [ "$status" -eq 0 ]; then
    echo "denylist: $class"
    echo "$hits" | sed 's/^/  /'
    fail=1
  elif [ "$status" -ne 1 ]; then
    echo "denylist: grep failed (status $status) on class: $class" >&2
    exit 2
  fi
}

for entry in "${generic[@]}"; do
  scan "${entry%%|*}" "${entry#*|}" 0
done
for entry in ${private[@]+"${private[@]}"}; do
  scan "${entry%%|*}" "${entry#*|}" 1
done

artifacts="$(find . \( -path ./target -o -path ./.git -o -path ./.venv \) -prune -o \
  \( -name '*.so' -o -name '*.dylib' -o -name '*.pyd' -o -name '*.pyc' -o -name '*.whl' \
  -o -name __pycache__ -o -name .pytest_cache -o -name '*.egg-info' \) -print)"
if [ -n "$artifacts" ]; then
  echo "denylist: build artifact (embeds absolute build paths; delete it, e.g. \`just clean-py\`)"
  echo "$artifacts" | sed 's/^/  /'
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  exit 1
fi
if [ "${#private[@]}" -eq 0 ]; then
  echo "denylist: clean (generic classes only: no extra list at $list)"
else
  echo "denylist: clean"
fi
