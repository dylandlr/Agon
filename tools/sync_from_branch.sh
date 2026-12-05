#!/usr/bin/env bash
# Replace a folder on this branch with the tip of another branch, keeping that branch's
# history as a parent of the new commit. Nothing outside the folder is touched.
#
#   tools/sync_from_branch.sh <branch> <folder> [subfolder-of-branch]
#
#   tools/sync_from_branch.sh origin/brains colony-sim
#   tools/sync_from_branch.sh origin/needs-arena eos
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,9p' "$0"
  exit 1
fi

ref="$1"
dir="${2%/}"
sub="${3:-}"

cd "$(git rev-parse --show-toplevel)"

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "Commit or stash your changes first." >&2
  exit 1
fi

sha="$(git rev-parse --short "$ref")"
tree="$ref"
[ -n "$sub" ] && tree="$ref:$sub"

if [ -d "$dir" ] && [ "$(git rev-parse "HEAD:$dir" 2>/dev/null)" = "$(git rev-parse "$tree^{tree}")" ]; then
  echo "$dir/ already matches $ref @ $sha. Nothing to do."
  exit 0
fi

# Record the branch as a parent without taking any of its files, then place its tree in the folder.
git merge -q -s ours --no-commit --allow-unrelated-histories "$ref" >/dev/null 2>&1 || true
if [ -d "$dir" ]; then
  git rm -r -q "$dir"
fi
git read-tree --prefix="$dir/" -u "$tree"
git commit -q -m "Sync $dir/ from ${ref#origin/} @ $sha"
echo "$dir/ now matches $ref @ $sha."
