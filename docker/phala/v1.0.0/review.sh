# Invoked with Bash by the tag workflow.
set -euo pipefail
maintenance=codex/sglang-v1.0.0-maintenance
[[ $(git rev-parse 'HEAD^{commit}') == "$GITHUB_SHA" ]]
git fetch --no-tags origin "$GITHUB_REF" "refs/heads/$maintenance:refs/remotes/origin/$maintenance"
[[ $(git rev-parse 'FETCH_HEAD^{commit}') == "$GITHUB_SHA" ]]
git merge-base --is-ancestor 168f85b3a1d85935da845cef2dd7fdd777329db1 "$GITHUB_SHA"
git merge-base --is-ancestor "$GITHUB_SHA" "refs/remotes/origin/$maintenance"
# Tie the tag to the merged PR. GitHub applies the maintenance branch's
# configured approval rules at merge time.
pr=$(gh api --paginate --slurp "repos/$GITHUB_REPOSITORY/commits/$GITHUB_SHA/pulls" |
  jq -er --arg sha "$GITHUB_SHA" --arg base "$maintenance" --arg repo "$GITHUB_REPOSITORY" '
    [ .[][] | select(.merged_at and .base.repo.full_name == $repo and .base.ref == $base and .merge_commit_sha == $sha) ] |
    select(length == 1) | .[0]')
number=$(jq -r '.number' <<<"$pr")
decision=$(gh pr view "$number" --repo "$GITHUB_REPOSITORY" --json reviewDecision --jq '.reviewDecision // ""')
case "$decision" in
  ''|APPROVED) ;;
  *) printf 'PR #%s review state: %s\n' "$number" "$decision" >&2; exit 1 ;;
esac
printf 'Maintenance PR #%s, branch `%s`, tagged commit `%s`\n' "$number" "$maintenance" "$GITHUB_SHA" >> "$GITHUB_STEP_SUMMARY"
