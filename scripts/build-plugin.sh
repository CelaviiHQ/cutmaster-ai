#!/usr/bin/env bash
# ============================================================================
# CutMaster AI — Plugin Builder
#
# Builds a Claude Code plugin ZIP containing:
#   .claude-plugin/plugin.json   plugin manifest; it carries the MCP server
#                                (`uvx cutmaster-ai==<version>`, no machine paths)
#   skills/                      Claude Code skills
#   agents/                      specialist agents and the two read-only reviewers
#   hooks/                       hooks.json, guard.py and the lists it reads
#   README.md, LICENSE
#
# The ZIP is checked before it is kept: the four directories are present,
# no file mentions a home directory or the build directory, no .env file is
# inside, and `claude plugin validate` passes when the claude CLI is installed.
#
# Usage:
#   bash scripts/build-plugin.sh                       # ZIP in the project root
#   bash scripts/build-plugin.sh --output ~/Desktop    # ZIP in a chosen folder
#   bash scripts/build-plugin.sh --skills-only         # no MCP server, no hooks: skills and agents only
#   bash scripts/build-plugin.sh --strict              # also fail on the plugin directory's warnings
#
# Load the ZIP for one session:  claude --plugin-dir ./cutmaster-ai-plugin-vX.Y.Z.zip
# Load the source tree:          claude --plugin-dir .
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"
if [[ "$(basename "$SCRIPT_DIR")" == "scripts" ]]; then
    PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

VERSION=$(grep '^version' "$PROJECT_DIR/pyproject.toml" | head -1 | sed 's/version = "\(.*\)"/\1/')
VERSION="${VERSION:-0.1.0}"

SKILLS_ONLY=false
STRICT=false
OUTPUT_DIR="$PROJECT_DIR"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
success() { echo -e "${GREEN}[OK]${NC}   $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERR]${NC}  $*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skills-only)  SKILLS_ONLY=true ;;
        --strict)       STRICT=true ;;
        --output)       shift; OUTPUT_DIR="$1" ;;
        --output=*)     OUTPUT_DIR="${1#--output=}" ;;
        --venv)         shift; warn "--venv is ignored: the plugin launches the server with uvx, not a local venv" ;;
        --venv=*)       warn "--venv is ignored: the plugin launches the server with uvx, not a local venv" ;;
        --help|-h)
            sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) warn "Unknown option: $1" ;;
    esac
    shift
done

echo ""
echo -e "  ${BOLD}${CYAN}CutMaster AI Plugin Builder${NC}"
echo -e "  Version: ${VERSION}"
echo ""

for need in .claude-plugin/plugin.json skills agents hooks/hooks.json hooks/guard.py; do
    if [[ ! -e "$PROJECT_DIR/$need" ]]; then
        error "$need not found"
        exit 1
    fi
done
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

STAGE_DIR=$(mktemp -d)
trap 'rm -rf "$STAGE_DIR"' EXIT
PLUGIN_DIR="$STAGE_DIR/plugin"
mkdir -p "$PLUGIN_DIR/.claude-plugin"

info "Staging plugin files..."
cp "$PROJECT_DIR/.claude-plugin/plugin.json" "$PLUGIN_DIR/.claude-plugin/"
for icon in "$PROJECT_DIR"/.claude-plugin/icon.png; do
    [[ -f "$icon" ]] && cp "$icon" "$PLUGIN_DIR/.claude-plugin/"
done
for dir in skills agents hooks; do
    rsync -a --exclude='__pycache__/' --exclude='*.pyc' --exclude='.DS_Store' \
        "$PROJECT_DIR/$dir/" "$PLUGIN_DIR/$dir/"
done
for file in README.md LICENSE; do
    [[ -f "$PROJECT_DIR/$file" ]] && cp "$PROJECT_DIR/$file" "$PLUGIN_DIR/$file"
done

if $SKILLS_ONLY; then
    # No server, no keys, and no hooks (they only guard the server's tools and shell commands).
    python3 - "$PLUGIN_DIR/.claude-plugin/plugin.json" <<'PY'
import json, sys
path = sys.argv[1]
data = json.load(open(path))
for key in ("mcpServers", "userConfig", "network"):
    data.pop(key, None)
json.dump(data, open(path, "w"), indent=2, ensure_ascii=False)
open(path, "a").write("\n")
PY
    rm -rf "$PLUGIN_DIR/hooks"
    info "Mode: skills and agents only (no mcpServers, no hooks)"
else
    info "MCP server: uvx, pinned to the release in plugin.json"
fi

# ---------------------------------------------------------------------------
# Check what is about to ship
# ---------------------------------------------------------------------------

fail=0
check() { error "$1"; fail=1; }

for dir in .claude-plugin skills agents; do
    [[ -d "$PLUGIN_DIR/$dir" ]] || check "missing directory: $dir/"
done
$SKILLS_ONLY || [[ -f "$PLUGIN_DIR/hooks/hooks.json" ]] || check "missing hooks/hooks.json"
[[ -n "$(find "$PLUGIN_DIR/skills" -name SKILL.md | head -1)" ]] || check "no skills/*/SKILL.md"
[[ -n "$(find "$PLUGIN_DIR/agents" -name '*.md' | head -1)" ]] || check "no agents/*.md"

# Every script a hook command names must be in the bundle.
if ! $SKILLS_ONLY; then
    while IFS= read -r script; do
        [[ -f "$PLUGIN_DIR/$script" ]] || check "hook script not in the bundle: $script"
    done < <(grep -o 'CLAUDE_PLUGIN_ROOT}/[A-Za-z0-9_./-]*' "$PLUGIN_DIR/hooks/hooks.json" | sed 's#CLAUDE_PLUGIN_ROOT}/##' | sort -u)
fi

if find "$PLUGIN_DIR" \( -name '.env' -o -name '.env.*' \) ! -name '.env.example' | grep -q .; then
    check "an environment file is inside the bundle"
fi

# No absolute path to a home directory or to this checkout in any text file.
if grep -rIl -E '/(Users|home)/[A-Za-z0-9_.-]+/' "$PLUGIN_DIR" >/dev/null 2>&1 \
    || grep -rIlF -e "$PROJECT_DIR" -e "$STAGE_DIR" "$PLUGIN_DIR" >/dev/null 2>&1; then
    grep -rIl -E '/(Users|home)/[A-Za-z0-9_.-]+/' "$PLUGIN_DIR" 2>/dev/null | sed "s#$PLUGIN_DIR/#  #" || true
    check "an absolute path is inside the bundle (listed above)"
fi

if command -v claude >/dev/null 2>&1; then
    flags=()
    $STRICT && flags+=(--strict)
    if out=$(claude plugin validate "$PLUGIN_DIR" ${flags[@]+"${flags[@]}"} 2>&1); then
        success "claude plugin validate passed"
    else
        echo "$out" | tail -25
        check "claude plugin validate failed"
    fi
else
    warn "claude CLI not found: skipped 'claude plugin validate'"
fi

if [[ $fail -ne 0 ]]; then
    error "Plugin not built."
    exit 1
fi

# ---------------------------------------------------------------------------
# Build ZIP
# ---------------------------------------------------------------------------

SKILL_COUNT=$(find "$PLUGIN_DIR/skills" -name "SKILL.md" | wc -l | tr -d ' ')
AGENT_COUNT=$(find "$PLUGIN_DIR/agents" -name "*.md" | wc -l | tr -d ' ')
FILE_COUNT=$(find "$PLUGIN_DIR" -type f | wc -l | tr -d ' ')

ARCHIVE_NAME="cutmaster-ai-plugin-v${VERSION}.zip"
ARCHIVE_PATH="$OUTPUT_DIR/$ARCHIVE_NAME"
rm -f "$ARCHIVE_PATH"
info "Creating plugin ZIP..."
( cd "$PLUGIN_DIR" && zip -r -q -X "$ARCHIVE_PATH" . -x '*.DS_Store' )

SIZE=$(du -h "$ARCHIVE_PATH" | cut -f1 | tr -d ' ')
echo ""
echo -e "  ${GREEN}${BOLD}Plugin built successfully!${NC}"
echo ""
echo -e "  ${BOLD}File:${NC}    $ARCHIVE_PATH ($SIZE)"
echo -e "  ${BOLD}Skills:${NC}  $SKILL_COUNT   ${BOLD}Agents:${NC} $AGENT_COUNT   ${BOLD}Files:${NC} $FILE_COUNT"
echo -e "  ${BOLD}Version:${NC} $VERSION"
echo ""
echo -e "  ${BOLD}Load the ZIP for one session:${NC} claude --plugin-dir $ARCHIVE_PATH"
echo -e "  ${BOLD}Load the source tree:${NC}         claude --plugin-dir $PROJECT_DIR"
echo ""
