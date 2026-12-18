#!/bin/sh
# ==============================================================================
# Whole Body Compute - 60-Second Sovereign Agent Runtime Installer
#
# What this script does (zero sudo, 100% inspectable):
#   1. Installs the `body` CLI into your user environment (uv / brew / pipx / venv)
#   2. Runs `body begin` to wire Blood-Brain Barrier hooks into your coding agents
#      (Claude Code, Cursor, Antigravity, Codex, Windsurf, Goose, OpenCode)
#   3. Runs a <5ms local reflex self-test + 30-day retroactive FinOps audit
#
# Prefer not to pipe curl to sh? Install directly instead:
#   macOS (Homebrew):  brew install wholebodycompute/tap/whole-body-compute && body begin
#   macOS / Linux:     uv tool install whole-body-compute && body begin
#
# Hosted at:
#   curl -fsSL https://wholebodycompute.com/begin | sh
# ==============================================================================
set -e

IS_TTY=0
if [ -t 1 ] && [ "${TERM:-dumb}" != "dumb" ] && [ -z "${NO_COLOR:-}" ]; then
  IS_TTY=1
fi

if [ "$IS_TTY" = "1" ]; then
  BOLD="\033[1m"
  DIM="\033[2m"
  CYAN="\033[36m"
  GREEN="\033[32m"
  YELLOW="\033[33m"
  RESET="\033[0m"
else
  BOLD=""
  DIM=""
  CYAN=""
  GREEN=""
  YELLOW=""
  RESET=""
fi

TICK_SLEEP="1"
if sleep 0.1 >/dev/null 2>&1; then
  TICK_SLEEP="0.2"
fi

ACTIVE_PID=""
INSTALL_LOG=""
LAST_ELAPSED=0

cleanup_on_signal() {
  if [ -n "${ACTIVE_PID:-}" ]; then
    kill "$ACTIVE_PID" 2>/dev/null || true
    wait "$ACTIVE_PID" 2>/dev/null || true
  fi
  if [ "$IS_TTY" = "1" ]; then
    printf "\r\033[2K"
  fi
  printf "${YELLOW}  ! Installer interrupted.${RESET}\n" >&2
  rm -f "${INSTALL_LOG:-}" 2>/dev/null || true
  exit 130
}

trap cleanup_on_signal INT TERM

render_bar() {
  _pct="$1"
  if [ "$_pct" -lt 0 ]; then _pct=0; fi
  if [ "$_pct" -gt 100 ]; then _pct=100; fi
  _filled=$(( _pct * 20 / 100 ))
  _empty=$(( 20 - _filled ))
  _bar=""
  _i=0
  while [ "$_i" -lt "$_filled" ]; do
    _bar="${_bar}█"
    _i=$(( _i + 1 ))
  done
  _i=0
  while [ "$_i" -lt "$_empty" ]; do
    _bar="${_bar}░"
    _i=$(( _i + 1 ))
  done
  printf "[%s] %3d%%" "$_bar" "$_pct"
}

step_done() {
  _pct="$1"
  _msg="$2"
  _bar_str="$(render_bar "$_pct")"
  if [ "$IS_TTY" = "1" ]; then
    printf "\r\033[2K${GREEN}  ✓${RESET} ${DIM}%s${RESET}  %s\n" "$_bar_str" "$_msg"
  else
    printf "  ✓ %s  %s\n" "$_bar_str" "$_msg"
  fi
}

step_note() {
  _msg="$1"
  if [ "$IS_TTY" = "1" ]; then
    printf "\r\033[2K${DIM}  • %s${RESET}\n" "$_msg"
  else
    printf "  • %s\n" "$_msg"
  fi
}

latest_log_detail() {
  _log_file="$1"
  _from_line="$2"
  if [ -z "$_log_file" ] || [ ! -s "$_log_file" ]; then
    return 0
  fi
  tail -n +"$_from_line" "$_log_file" 2>/dev/null \
    | tr '\r' '\n' \
    | awk '{
        gsub(/\033\[[0-9;]*[A-Za-z]/, "");
        gsub(/^[[:space:]]+|[[:space:]]+$/, "");
        if (length($0) > 0) last = $0;
      }
      END { print last }' \
    | cut -c1-46
}

run_with_progress() {
  _label="$1"
  _start_pct="$2"
  _end_pct="$3"
  shift 3

  if [ -z "${INSTALL_LOG:-}" ] || [ "$INSTALL_LOG" = "/dev/null" ]; then
    INSTALL_LOG="$(mktemp "${TMPDIR:-/tmp}/wbc_install.XXXXXX" 2>/dev/null || printf '/dev/null')"
  fi

  _start_lines=0
  if [ "$INSTALL_LOG" != "/dev/null" ] && [ -f "$INSTALL_LOG" ]; then
    _start_lines="$(wc -l < "$INSTALL_LOG" 2>/dev/null | tr -d ' ' || printf '0')"
  fi
  _next_line=$(( _start_lines + 1 ))

  _start_ts="$(date +%s)"
  "$@" >>"$INSTALL_LOG" 2>&1 &
  _cmd_pid=$!
  ACTIVE_PID="$_cmd_pid"

  _frame=0
  _last_print_ts=-10
  _span=$(( _end_pct - _start_pct - 2 ))
  if [ "$_span" -lt 1 ]; then _span=1; fi

  while kill -0 "$_cmd_pid" 2>/dev/null; do
    _now_ts="$(date +%s)"
    _elapsed=$(( _now_ts - _start_ts ))
    _pct=$(( _start_pct + (_span * _elapsed) / (_elapsed + 10) ))
    if [ "$_pct" -ge "$_end_pct" ]; then
      _pct=$(( _end_pct - 1 ))
    fi

    _detail=""
    if [ "$INSTALL_LOG" != "/dev/null" ]; then
      _detail="$(latest_log_detail "$INSTALL_LOG" "$_next_line")"
    fi
    _bar_str="$(render_bar "$_pct")"

    if [ "$IS_TTY" = "1" ]; then
      case $(( _frame % 10 )) in
        0) _spin="⠋" ;;
        1) _spin="⠙" ;;
        2) _spin="⠹" ;;
        3) _spin="⠸" ;;
        4) _spin="⠼" ;;
        5) _spin="⠴" ;;
        6) _spin="⠦" ;;
        7) _spin="⠧" ;;
        8) _spin="⠇" ;;
        *) _spin="⠏" ;;
      esac
      if [ -n "$_detail" ]; then
        printf "\r\033[2K${CYAN}  %s${RESET} %s  %s ${DIM}· %s (%ds)${RESET}" "$_spin" "$_bar_str" "$_label" "$_detail" "$_elapsed"
      else
        printf "\r\033[2K${CYAN}  %s${RESET} %s  %s ${DIM}(%ds)${RESET}" "$_spin" "$_bar_str" "$_label" "$_elapsed"
      fi
    else
      if [ $(( _now_ts - _last_print_ts )) -ge 5 ]; then
        if [ -n "$_detail" ]; then
          printf "  • %s  %s · %s (%ds)\n" "$_bar_str" "$_label" "$_detail" "$_elapsed"
        else
          printf "  • %s  %s (%ds)\n" "$_bar_str" "$_label" "$_elapsed"
        fi
        _last_print_ts="$_now_ts"
      fi
    fi

    _frame=$(( _frame + 1 ))
    sleep "$TICK_SLEEP" 2>/dev/null || sleep 1
  done

  _cmd_rc=0
  wait "$_cmd_pid" || _cmd_rc=$?
  ACTIVE_PID=""
  LAST_ELAPSED=$(( $(date +%s) - _start_ts ))

  if [ "$IS_TTY" = "1" ]; then
    printf "\r\033[2K"
  fi
  return "$_cmd_rc"
}

bootstrap_uv_installer() {
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_PRINT_QUIET=1 sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | env UV_PRINT_QUIET=1 sh
  else
    return 1
  fi
}

install_in_isolated_venv() {
  _venv_dir="$1"
  _target_pkg="$2"
  _git_fallback="$3"
  python3 -m venv "$_venv_dir" || return 1
  if [ -n "$_git_fallback" ]; then
    "$_venv_dir/bin/pip" install "$_target_pkg" || "$_venv_dir/bin/pip" install "$_git_fallback" || return 1
  else
    "$_venv_dir/bin/pip" install "$_target_pkg" || return 1
  fi
  if [ -x "$_venv_dir/bin/body" ]; then
    mkdir -p "$HOME/.local/bin" 2>/dev/null || true
    ln -sf "$_venv_dir/bin/body" "$HOME/.local/bin/body" 2>/dev/null || true
    ln -sf "$_venv_dir/bin/wbc" "$HOME/.local/bin/wbc" 2>/dev/null || true
    ln -sf "$_venv_dir/bin/body-immune-hook" "$HOME/.local/bin/body-immune-hook" 2>/dev/null || true
    return 0
  fi
  return 1
}

persist_login_path() {
  [ -n "${HOME:-}" ] || return 0
  _shell_base="$(basename "${SHELL:-}" 2>/dev/null || true)"
  if [ "$OS_NAME" = "Darwin" ] || [ "$_shell_base" = "zsh" ]; then
    _profile="$HOME/.zprofile"
  elif [ "$_shell_base" = "bash" ] && [ -f "$HOME/.bash_profile" ]; then
    _profile="$HOME/.bash_profile"
  else
    _profile="$HOME/.profile"
  fi

  _persisted=""
  if [ -d "$HOME/.local/bin" ]; then
    if [ ! -f "$_profile" ] || ! grep -Fq '.local/bin' "$_profile" 2>/dev/null; then
      if {
        printf '\n# Added by Whole Body Compute installer\n'
        printf 'export PATH="$HOME/.local/bin:$PATH"\n'
      } >> "$_profile" 2>/dev/null; then
        _persisted="${_persisted:+${_persisted}, }~/.local/bin"
      fi
    fi
  fi

  if [ "$OS_NAME" = "Darwin" ] && [ -x "/opt/homebrew/bin/brew" ]; then
    if [ ! -f "$_profile" ] || ! grep -Fq '/opt/homebrew/bin' "$_profile" 2>/dev/null; then
      if {
        printf '\n# Added by Whole Body Compute installer (Homebrew)\n'
        printf 'eval "$(/opt/homebrew/bin/brew shellenv)"\n'
      } >> "$_profile" 2>/dev/null; then
        _persisted="${_persisted:+${_persisted}, }/opt/homebrew/bin"
      fi
    fi
  fi

  if [ -n "$_persisted" ]; then
    step_note "Persisted ${_persisted} to ${_profile}"
  fi
}

printf "\n${BOLD}${CYAN}Whole Body Compute - Sovereign Agent OS Awakening${RESET}\n"
printf "════════════════════════════════════════════════════════════════════\n"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [ "$OS_NAME" = "Darwin" ] && [ "$ARCH_NAME" = "arm64" ]; then
  printf "  • Platform: %s (%s) ${DIM}· Apple Silicon Metal ready${RESET}\n" "$OS_NAME" "$ARCH_NAME"
elif [ "$OS_NAME" = "Darwin" ]; then
  printf "  • Platform: %s (%s) ${DIM}· macOS native${RESET}\n" "$OS_NAME" "$ARCH_NAME"
else
  printf "  • Platform: %s (%s)\n" "$OS_NAME" "$ARCH_NAME"
  printf "${GREEN}  ✓ Linux/POSIX host: Blood-Brain Barrier hooks, <5ms AST slicer & FinOps shield active natively.${RESET}\n"
fi
printf "  • Workspace: %s\n\n" "$(pwd)"

# 1. Inspect environment & locate/install Whole Body Compute CLI (`body`)
SCRIPT_DIR="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd || true)"
GIT_REPO_URL="git+https://github.com/wholebodycompute/whole-body-compute.git"
LOCAL_SRC=""
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  LOCAL_SRC="$SCRIPT_DIR"
fi

ADDED_LOCAL_BIN=0
if [ -x "$HOME/.local/bin/uv" ] || [ -x "$HOME/.local/bin/body" ]; then
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *)
      PATH="$HOME/.local/bin:$PATH"
      export PATH
      ADDED_LOCAL_BIN=1
      ;;
  esac
fi
if [ -x "$HOME/.cargo/bin/uv" ]; then
  case ":$PATH:" in
    *":$HOME/.cargo/bin:"*) ;;
    *)
      PATH="$HOME/.cargo/bin:$PATH"
      export PATH
      ;;
  esac
fi

DETECTED_TOOLS=""
if command -v uv >/dev/null 2>&1; then
  UV_VER="$(uv --version 2>/dev/null | awk '{print $2}' || true)"
  DETECTED_TOOLS="${DETECTED_TOOLS:+${DETECTED_TOOLS}, }uv${UV_VER:+ $UV_VER}"
fi
if command -v brew >/dev/null 2>&1; then
  DETECTED_TOOLS="${DETECTED_TOOLS:+${DETECTED_TOOLS}, }brew"
fi
if command -v pipx >/dev/null 2>&1; then
  DETECTED_TOOLS="${DETECTED_TOOLS:+${DETECTED_TOOLS}, }pipx"
fi
if command -v python3 >/dev/null 2>&1; then
  PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || true)"
  DETECTED_TOOLS="${DETECTED_TOOLS:+${DETECTED_TOOLS}, }python${PY_VER:+ $PY_VER}"
fi
if [ -n "$LOCAL_SRC" ]; then
  DETECTED_TOOLS="${DETECTED_TOOLS:+${DETECTED_TOOLS}, }local checkout"
fi
step_done 15 "Environment ready (${DETECTED_TOOLS:-minimal POSIX})"

INSTALLED_VIA=""

upgrade_existing_body() {
  _body_path="$1"
  _body_target="$_body_path"
  if command -v readlink >/dev/null 2>&1; then
    _rl="$(readlink "$_body_path" 2>/dev/null || true)"
    if [ -n "$_rl" ]; then
      _body_target="$_rl"
    fi
  fi
  _body_shebang="$(head -n 1 "$_body_path" 2>/dev/null | sed -n 's/^#![[:space:]]*//p' | awk '{print $1}' || true)"

  # 1. Isolated WBC user venv (~/.whole_body_compute/venv)
  case "$_body_path:$_body_target:$_body_shebang" in
    *"/.whole_body_compute/venv/"*)
      if [ -x "$HOME/.whole_body_compute/venv/bin/python" ]; then
        if run_with_progress "Upgrading CLI in isolated venv" 45 80 "$HOME/.whole_body_compute/venv/bin/python" -m pip install --upgrade --quiet whole-body-compute; then
          step_done 80 "CLI up to date in isolated venv (${LAST_ELAPSED}s)"
          return 0
        elif run_with_progress "Syncing latest CLI in isolated venv via GitHub" 60 80 "$HOME/.whole_body_compute/venv/bin/python" -m pip install --upgrade --quiet "$GIT_REPO_URL"; then
          step_done 80 "Synced latest CLI in isolated venv (${LAST_ELAPSED}s)"
          return 0
        fi
      fi
      ;;
  esac

  # 2. Homebrew (/opt/homebrew, /usr/local/Cellar, linuxbrew)
  case "$_body_path:$_body_target:$_body_shebang" in
    *"/opt/homebrew/"*|*"/Cellar/whole-body-compute/"*|*"/linuxbrew/"*)
      if command -v brew >/dev/null 2>&1; then
        if run_with_progress "Checking for CLI updates via Homebrew" 45 80 brew upgrade wholebodycompute/tap/whole-body-compute; then
          step_done 80 "CLI up to date via Homebrew (${LAST_ELAPSED}s)"
          return 0
        fi
      fi
      ;;
  esac

  # 3. pipx venv
  case "$_body_path:$_body_target:$_body_shebang" in
    *"/pipx/venvs/whole-body-compute/"*)
      if command -v pipx >/dev/null 2>&1; then
        if run_with_progress "Checking for CLI updates via pipx" 45 80 pipx upgrade whole-body-compute; then
          step_done 80 "CLI up to date via pipx (${LAST_ELAPSED}s)"
          return 0
        fi
      fi
      ;;
  esac

  # 4. uv tool (explicit match or general uv fallback)
  if command -v uv >/dev/null 2>&1; then
    if run_with_progress "Checking for CLI updates via uv" 45 80 uv tool upgrade whole-body-compute; then
      if [ -x "$HOME/.local/bin/body" ]; then
        PATH="$HOME/.local/bin:$PATH"
        export PATH
      fi
      step_done 80 "CLI up to date via uv (${LAST_ELAPSED}s)"
      return 0
    elif run_with_progress "Installing latest CLI via uv" 55 80 uv tool install --upgrade whole-body-compute; then
      if [ -x "$HOME/.local/bin/body" ]; then
        PATH="$HOME/.local/bin:$PATH"
        export PATH
      fi
      step_done 80 "CLI up to date via uv (${LAST_ELAPSED}s)"
      return 0
    elif run_with_progress "Syncing latest CLI via GitHub source" 65 80 uv tool install --force "$GIT_REPO_URL"; then
      if [ -x "$HOME/.local/bin/body" ]; then
        PATH="$HOME/.local/bin:$PATH"
        export PATH
      fi
      step_done 80 "Synced latest CLI from GitHub (${LAST_ELAPSED}s)"
      return 0
    fi
  fi

  # 5. Direct Python / pip --user / custom venv shebang fallback (when uv is unavailable)
  if [ -n "$_body_shebang" ] && [ -x "$_body_shebang" ]; then
    if run_with_progress "Checking for CLI updates via pip" 45 80 "$_body_shebang" -m pip install --upgrade --quiet whole-body-compute; then
      step_done 80 "CLI up to date via pip (${LAST_ELAPSED}s)"
      return 0
    elif run_with_progress "Checking for user CLI updates via pip" 55 80 "$_body_shebang" -m pip install --user --upgrade --quiet whole-body-compute; then
      step_done 80 "CLI up to date via pip --user (${LAST_ELAPSED}s)"
      return 0
    fi
  fi

  step_done 80 "Using existing CLI installation"
  return 0
}

if command -v body >/dev/null 2>&1; then
  BODY_FOUND="$(command -v body)"
  step_done 40 "Found existing 'body' CLI: $BODY_FOUND"
  if [ -z "$LOCAL_SRC" ] && [ "${WBC_SKIP_UPGRADE:-0}" != "1" ]; then
    upgrade_existing_body "$BODY_FOUND"
  else
    step_done 80 "Using existing CLI installation"
  fi
elif [ "${WBC_ALLOW_WORKSPACE_VENV:-0}" = "1" ] && [ -x "./.venv/bin/body" ]; then
  PATH="$(pwd)/.venv/bin:$PATH"
  export PATH
  step_done 80 "Found workspace '.venv/bin/body' CLI"
else
  INSTALL_LOG="$(mktemp "${TMPDIR:-/tmp}/wbc_install.XXXXXX" 2>/dev/null || printf '/dev/null')"

  if command -v brew >/dev/null 2>&1 && [ "$OS_NAME" = "Darwin" ] && [ -z "$LOCAL_SRC" ] && [ "${WBC_PREFER_BREW:-0}" = "1" ]; then
    if run_with_progress "Installing via Homebrew tap" 20 80 brew install wholebodycompute/tap/whole-body-compute; then
      INSTALLED_VIA="Homebrew"
    else
      step_note "Homebrew install did not complete - trying next method..."
    fi
  fi

  if ! command -v body >/dev/null 2>&1 && command -v uv >/dev/null 2>&1; then
    if [ -n "$LOCAL_SRC" ]; then
      if run_with_progress "Installing from local source via uv" 20 80 uv tool install --force "$LOCAL_SRC"; then
        INSTALLED_VIA="uv (local source)"
      fi
    else
      if run_with_progress "Installing whole-body-compute via uv" 20 80 uv tool install whole-body-compute; then
        INSTALLED_VIA="uv"
      else
        step_note "PyPI wheel unavailable - installing from GitHub via uv..."
        if run_with_progress "Installing from GitHub via uv" 45 80 uv tool install "$GIT_REPO_URL"; then
          INSTALLED_VIA="uv (GitHub)"
        fi
      fi
    fi
  fi

  # Note: Homebrew tap formula is strictly opt-in via WBC_PREFER_BREW=1 above;
  # default macOS installs prefer uv / pipx / isolated venv so users always get
  # the latest PyPI release instead of a lagging Homebrew formula.

  if ! command -v body >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/body" ]; then
    if command -v pipx >/dev/null 2>&1; then
      if [ -n "$LOCAL_SRC" ]; then
        if run_with_progress "Installing from local source via pipx" 35 80 pipx install "$LOCAL_SRC"; then
          INSTALLED_VIA="pipx (local source)"
        fi
      else
        if run_with_progress "Installing whole-body-compute via pipx" 35 80 pipx install whole-body-compute; then
          INSTALLED_VIA="pipx"
        elif run_with_progress "Installing from GitHub via pipx" 55 80 pipx install "$GIT_REPO_URL"; then
          INSTALLED_VIA="pipx (GitHub)"
        fi
      fi
    elif command -v python3 >/dev/null 2>&1; then
      if [ -n "$LOCAL_SRC" ]; then
        if run_with_progress "Installing from local source via pip" 35 75 python3 -m pip install --user "$LOCAL_SRC"; then
          INSTALLED_VIA="pip (local source)"
        fi
      else
        if run_with_progress "Installing whole-body-compute via pip" 35 75 python3 -m pip install --user whole-body-compute; then
          INSTALLED_VIA="pip"
        elif run_with_progress "Installing from GitHub via pip" 50 75 python3 -m pip install --user "$GIT_REPO_URL"; then
          INSTALLED_VIA="pip (GitHub)"
        fi
      fi
      # PEP 668 externally-managed-environment fallback: create isolated user venv at ~/.whole_body_compute/venv
      if ! command -v body >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/body" ]; then
        WBC_VENV="$HOME/.whole_body_compute/venv"
        step_note "System Python is externally managed - creating isolated venv at ~/.whole_body_compute/venv..."
        if [ -n "$LOCAL_SRC" ]; then
          if run_with_progress "Creating isolated venv & installing CLI" 50 80 install_in_isolated_venv "$WBC_VENV" "$LOCAL_SRC" ""; then
            INSTALLED_VIA="isolated venv"
          fi
        else
          if run_with_progress "Creating isolated venv & installing CLI" 50 80 install_in_isolated_venv "$WBC_VENV" "whole-body-compute" "$GIT_REPO_URL"; then
            INSTALLED_VIA="isolated venv"
          fi
        fi
      fi
    fi
  fi

  # Stock Ubuntu / WSL / minimal Linux fallback (where python3-pip and python3-venv are missing by default):
  # automatically bootstrap standalone `uv` into ~/.local/bin (no sudo required) and install whole-body-compute.
  if ! command -v body >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/body" ] && [ -z "$LOCAL_SRC" ]; then
    if run_with_progress "Bootstrapping standalone uv (no sudo)" 40 60 bootstrap_uv_installer; then
      step_done 60 "Bootstrapped uv package manager (${LAST_ELAPSED}s)"
    fi
    for uv_cand_dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
      if [ -x "$uv_cand_dir/uv" ]; then
        PATH="$uv_cand_dir:$PATH"
        export PATH
      fi
    done
    if command -v uv >/dev/null 2>&1; then
      if run_with_progress "Installing whole-body-compute via uv" 60 80 uv tool install whole-body-compute; then
        INSTALLED_VIA="uv (bootstrapped)"
      elif run_with_progress "Installing from GitHub via uv" 70 80 uv tool install "$GIT_REPO_URL"; then
        INSTALLED_VIA="uv (bootstrapped GitHub)"
      fi
    fi
  fi

  if [ -x "$HOME/.local/bin/body" ]; then
    case ":$PATH:" in
      *":$HOME/.local/bin:"*) ;;
      *)
        PATH="$HOME/.local/bin:$PATH"
        export PATH
        ADDED_LOCAL_BIN=1
        ;;
    esac
  fi

  if [ -n "$INSTALLED_VIA" ]; then
    step_done 80 "Installed whole-body-compute via ${INSTALLED_VIA} (${LAST_ELAPSED}s)"
  fi
fi

# 2. Verify CLI & awaken the current workspace (`body begin`)
persist_login_path

if command -v body >/dev/null 2>&1; then
  BODY_BIN="$(command -v body)"
  BODY_VER="$("$BODY_BIN" --version 2>/dev/null | head -n 1 || true)"
  if [ -n "$BODY_VER" ]; then
    step_done 90 "Verified CLI: $BODY_BIN ($BODY_VER)"
  else
    step_done 90 "Verified CLI: $BODY_BIN"
  fi
  if [ "$ADDED_LOCAL_BIN" = "1" ]; then
    step_note 'Added ~/.local/bin to PATH for this session - run `export PATH="$HOME/.local/bin:$PATH"` or open a new terminal for chained commands'
  fi
  step_done 100 "Awakening workspace (body begin)..."
  rm -f "${INSTALL_LOG:-}" 2>/dev/null || true
  exec body begin "$@"
elif [ "${WBC_ALLOW_WORKSPACE_VENV:-0}" = "1" ] && [ -x "./.venv/bin/body" ]; then
  step_done 100 "Awakening workspace (./.venv/bin/body begin)..."
  rm -f "${INSTALL_LOG:-}" 2>/dev/null || true
  exec ./.venv/bin/body begin "$@"
elif python3 -P -c "import whole_body_compute" >/dev/null 2>&1; then
  step_done 100 "Awakening workspace (python3 -m whole_body_compute.cli begin)..."
  rm -f "${INSTALL_LOG:-}" 2>/dev/null || true
  exec python3 -P -m whole_body_compute.cli begin "$@"
else
  printf "${YELLOW}  ! Automatic CLI install did not complete on this Python/OS setup.${RESET}\n" >&2
  if [ -n "${INSTALL_LOG:-}" ] && [ -s "$INSTALL_LOG" ]; then
    printf "  • Installer log tail:\n" >&2
    tail -n 6 "$INSTALL_LOG" >&2 || true
    rm -f "$INSTALL_LOG" 2>/dev/null || true
  fi
  printf "\n  Install explicitly with either:\n" >&2
  printf "    brew install wholebodycompute/tap/whole-body-compute && body begin\n" >&2
  printf "    uv tool install whole-body-compute && body begin\n\n" >&2
  exit 1
fi
