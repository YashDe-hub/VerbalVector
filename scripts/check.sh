#!/usr/bin/env bash
# One command for the checks a change must pass before it becomes a PR.
# CI runs this same script (one group per job), so local and CI checks cannot drift.
#
# Usage: scripts/check.sh [group ...]
#   groups: backend frontend audit secrets   (default: all four)
#
# Every check runs even if an earlier one failed; the summary lists what failed and
# the exit status is non-zero if anything did. Dependencies are installed only when
# missing or out of date with the lockfiles.
#
# Needs: uv, Node 24 + npm (see .nvmrc). `secrets` also needs gitleaks; without it the
# group is reported as SKIPPED locally (CI installs it, and fails if it is missing).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

# Every uv command must match uv.lock exactly (same as CI): fail on drift, never re-lock.
export UV_LOCKED=1

ALL_GROUPS=(backend frontend audit secrets)
FAILED=()
SKIPPED=()
RESULTS=()

if [[ -t 1 ]]; then BOLD=$'\e[1m'; RED=$'\e[31m'; GREEN=$'\e[32m'; YELLOW=$'\e[33m'; RESET=$'\e[0m'
else BOLD=""; RED=""; GREEN=""; YELLOW=""; RESET=""; fi

# run NAME CMD... : run one check, record pass/fail and its duration, never abort.
run() {
  local name="$1"; shift
  local start=$SECONDS
  printf '\n%s==> %s%s\n' "$BOLD" "$name" "$RESET"
  "$@"
  local status=$?
  local took=$((SECONDS - start))
  if [[ $status -eq 0 ]]; then
    RESULTS+=("${GREEN}PASS${RESET}  ${name} (${took}s)")
  else
    RESULTS+=("${RED}FAIL${RESET}  ${name} (${took}s, exit ${status})")
    FAILED+=("$name")
  fi
  return "$status"
}

# blocked NAME REASON : a check that could not run because its setup failed (counts as a failure).
blocked() {
  RESULTS+=("${RED}FAIL${RESET}  $1 (not run: $2)")
  FAILED+=("$1")
}

skip() {
  RESULTS+=("${YELLOW}SKIP${RESET}  $1 ($2)")
  SKIPPED+=("$1")
}

require_tool() {
  command -v "$1" >/dev/null 2>&1 && return 0
  echo "missing tool: $1 — $2" >&2
  return 1
}

# npm ci only when node_modules is missing or older than package-lock.json.
frontend_install() {
  require_tool node "install Node 24 (see .nvmrc)" || return 1
  require_tool npm "install Node 24 (see .nvmrc)" || return 1
  local want have
  want="$(tr -d '[:space:]' < .nvmrc)"
  have="$(node --version | sed -E 's/^v([0-9]+).*/\1/')"
  if [[ "$have" != "$want" ]]; then
    echo "warning: Node $have in use, .nvmrc pins $want; CI uses $want" >&2
  fi
  if [[ -f frontend/node_modules/.package-lock.json && \
        ! frontend/package-lock.json -nt frontend/node_modules/.package-lock.json ]]; then
    echo "frontend dependencies up to date"
    return 0
  fi
  (cd frontend && npm ci --no-audit --no-fund)
}

backend_install() {
  require_tool uv "see https://docs.astral.sh/uv/getting-started/installation/" || return 1
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "warning: ffmpeg not found; the app needs it to decode uploads (tests do not)" >&2
  fi
  # uv sync is a fast no-op when .venv already matches uv.lock.
  uv sync --locked
}

group_backend() {
  if ! run "backend: install (uv sync)" backend_install; then
    blocked "backend: tests" "install failed"; return
  fi
  if ! run "backend: test assets (embedding model, NLTK data)" uv run python scripts/prefetch_test_assets.py; then
    blocked "backend: tests" "test assets missing"; return
  fi
  # Only scripts/ is lint-clean today; src/, api.py and tests/ join when M2b-2 lands.
  run "backend: ruff (scripts/)" uv run ruff check scripts
  # Offline, sockets disabled; the 60% coverage floor comes from [tool.coverage] in pyproject.toml.
  run "backend: pytest + coverage floor" env HF_HUB_OFFLINE=1 uv run pytest --cov -q
}

group_frontend() {
  if ! run "frontend: install (npm ci)" frontend_install; then
    blocked "frontend: typecheck + tests" "install failed"; return
  fi
  run "frontend: typecheck (tsc)" bash -c 'cd frontend && npx tsc --noEmit -p tsconfig.app.json'
  # The 67% line-coverage floor comes from frontend/vitest.config.ts.
  run "frontend: vitest + coverage floor" bash -c 'cd frontend && npx vitest run --coverage'
}

pip_audit() {
  local ignores
  # Separate assignment so an expired allowlist entry (non-zero exit) fails this check.
  ignores="$(uv run --only-group dev python scripts/check_allowlist.py --ecosystem pip)" || return 1
  # sed strips the "+cpu" local version label (PyPI/OSV cannot resolve it); --strict fails
  # if any package still cannot be audited. $ignores is intentionally unquoted (word-split).
  # shellcheck disable=SC2086
  uv export --locked --no-hashes --no-emit-project \
    | sed -E 's/==([0-9][0-9.]*)\+cpu/==\1/' \
    | uv run --only-group dev pip-audit -r /dev/stdin --no-deps --disable-pip --strict $ignores
}

npm_audit() {
  local args
  args="$(uv run --only-group dev python scripts/check_allowlist.py --ecosystem npm)" || return 1
  # shellcheck disable=SC2086
  (cd frontend && npx audit-ci $args)
}

group_audit() {
  require_tool uv "see https://docs.astral.sh/uv/getting-started/installation/" \
    || { blocked "audit: python + npm" "uv missing"; return; }
  run "audit: python (pip-audit, dated allowlist)" pip_audit
  if ! run "audit: frontend install (npm ci)" frontend_install; then
    blocked "audit: npm (audit-ci)" "install failed"; return
  fi
  run "audit: npm (audit-ci, dated allowlist)" npm_audit
}

group_secrets() {
  if ! command -v gitleaks >/dev/null 2>&1; then
    if [[ -n "${CI:-}" ]]; then
      blocked "secrets: gitleaks (full history)" "gitleaks not installed"
    else
      skip "secrets: gitleaks (full history)" "gitleaks not installed; CI runs it — brew install gitleaks"
    fi
    return
  fi
  run "secrets: gitleaks (full history)" gitleaks git --redact --exit-code 1 .
}

main() {
  local groups=("$@")
  [[ ${#groups[@]} -eq 0 ]] && groups=("${ALL_GROUPS[@]}")
  local g
  for g in "${groups[@]}"; do
    case "$g" in
      backend|frontend|audit|secrets) ;;
      *) echo "unknown group '$g' (expected: ${ALL_GROUPS[*]})" >&2; exit 2 ;;
    esac
  done

  local start=$SECONDS
  for g in "${groups[@]}"; do "group_$g"; done

  printf '\n%sSummary (%ss)%s\n' "$BOLD" "$((SECONDS - start))" "$RESET"
  printf '  %s\n' "${RESULTS[@]}"
  if [[ ${#FAILED[@]} -gt 0 ]]; then
    printf '\n%sFAILED (%d):%s\n' "$RED" "${#FAILED[@]}" "$RESET"
    printf '  - %s\n' "${FAILED[@]}"
    exit 1
  fi
  if [[ ${#SKIPPED[@]} -gt 0 ]]; then
    printf '\n%sAll checks that ran passed; %d skipped (see above).%s\n' "$YELLOW" "${#SKIPPED[@]}" "$RESET"
  else
    printf '\n%sAll checks passed.%s\n' "$GREEN" "$RESET"
  fi
}

main "$@"
