#!/usr/bin/env bash
# Create the GitHub repo, push, and serve docs/ (the interactive viewer) on GitHub Pages.
# Run from your own terminal; needs the GitHub CLI (`brew install gh`) and `gh auth login`.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-music-inspiration-sherlock}"

gh auth status >/dev/null || gh auth login --web
OWNER="$(gh api user --jq .login)"

if git remote get-url origin >/dev/null 2>&1; then
  git push -u origin main
else
  gh repo create "$NAME" --public --source=. --remote=origin --push \
    --description "Which bits of a song are plausibly inspired by earlier music: melody, rhythm and harmony analysis with open-source MIR tools"
fi

# Enable GitHub Pages from main:/docs (ignore the error if it is already enabled)
gh api -X POST "repos/$OWNER/$NAME/pages" -f "source[branch]=main" -f "source[path]=/docs" >/dev/null 2>&1 \
  || gh api -X PUT "repos/$OWNER/$NAME/pages" -f "source[branch]=main" -f "source[path]=/docs" >/dev/null

echo "Repo:   https://github.com/$OWNER/$NAME"
echo "Viewer: https://$OWNER.github.io/$NAME/  (first build takes a minute or two)"
