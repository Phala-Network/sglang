# Invoked with Bash by the tag workflow.
set -euo pipefail
maintenance=phala/base-glm-5.4
[[ $(git rev-parse 'HEAD^{commit}') == "$GITHUB_SHA" ]]
git fetch --no-tags origin "refs/heads/$maintenance:refs/remotes/origin/$maintenance"
git merge-base --is-ancestor 7dd44235c4d3f6315d781ba928da5a3259d708f9 "$GITHUB_SHA"
git merge-base --is-ancestor "$GITHUB_SHA" "refs/remotes/origin/$maintenance"
case "$GITHUB_EVENT_NAME" in
  release)
    git fetch --no-tags origin "$GITHUB_REF"
    [[ $(git rev-parse 'FETCH_HEAD^{commit}') == "$GITHUB_SHA" ]]
    gh release view "$GITHUB_REF_NAME" --repo "$GITHUB_REPOSITORY" --json tagName,isDraft,isPrerelease,publishedAt |
      jq -e --arg tag "$GITHUB_REF_NAME" '.tagName == $tag and .publishedAt != null and (.isDraft or .isPrerelease | not)' >/dev/null
    ;;
  workflow_dispatch)
    [[ "$GITHUB_REF" == "refs/heads/$maintenance" && $(git rev-parse "origin/$maintenance") == "$GITHUB_SHA" ]]
    ;;
  *) exit 1 ;;
esac
# Both paths build the exact source tree qualified by the merged maintenance PR.
pr=$(gh api --paginate --slurp "repos/$GITHUB_REPOSITORY/commits/$GITHUB_SHA/pulls" |
  jq -er --arg sha "$GITHUB_SHA" --arg base "$maintenance" --arg repo "$GITHUB_REPOSITORY" '
    [ .[][] | select(.merged_at and .base.repo.full_name == $repo and .base.ref == $base and .merge_commit_sha == $sha) ] |
    select(length == 1) | .[0]')
number=$(jq -r '.number' <<<"$pr")
head=$(jq -er '.head.sha' <<<"$pr")
branch=$(jq -er '.head.ref' <<<"$pr")
# A merged PR's run can have an empty pull_requests array. The immutable
# source tree is the input to qualification and must also be the tagged tree.
[[ $(git rev-parse "$head^{tree}") == $(git rev-parse "$GITHUB_SHA^{tree}") ]]
gh api -X GET "repos/$GITHUB_REPOSITORY/actions/workflows/phala-source-check.yml/runs" \
  -f event=pull_request -f head_sha="$head" -f per_page=100 |
  jq -e --arg head "$head" --arg branch "$branch" --arg repo "$GITHUB_REPOSITORY" '
    any(.workflow_runs[]; .event == "pull_request" and .head_sha == $head and
        .head_branch == $branch and .head_repository.full_name == $repo and
        .path == ".github/workflows/phala-source-check.yml" and .conclusion == "success")' >/dev/null
decision=$(gh pr view "$number" --repo "$GITHUB_REPOSITORY" --json reviewDecision --jq '.reviewDecision // ""')
case "$decision" in
  ''|APPROVED) ;;
  *) printf 'PR #%s review state: %s\n' "$number" "$decision" >&2; exit 1 ;;
esac
printf 'Maintenance PR #%s, branch `%s`, source `%s`\n' "$number" "$maintenance" "$GITHUB_SHA" >> "$GITHUB_STEP_SUMMARY"
