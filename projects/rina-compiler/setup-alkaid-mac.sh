#!/usr/bin/env bash
# Source after activating rina-compiler-mac:
#   source ./setup-alkaid-mac.sh

if [ -n "${ZSH_VERSION:-}" ]; then
    case $ZSH_EVAL_CONTEXT in
        *:file) ;;
        *) echo "Source this script: source ./setup-alkaid-mac.sh" >&2; exit 1 ;;
    esac
elif [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "Source this script: source ./setup-alkaid-mac.sh" >&2
    exit 1
fi

_rina_setup_alkaid() {
    local script_path project_dir venv_dir

    if [ "$(uname -s)" != Darwin ]; then
        echo "This setup script supports macOS only." >&2
        return 1
    fi
    if [ -n "${ZSH_VERSION:-}" ]; then
        eval 'script_path=${(%):-%x}'
    else
        script_path=${BASH_SOURCE[0]}
    fi
    project_dir=$(cd "$(dirname "$script_path")" && pwd -P) || return 1
    venv_dir="$project_dir/.venv-alkaid"

    if [ ! -e "$venv_dir" ]; then
        echo "Creating an isolated Alkaid environment in $venv_dir"
        python -m venv "$venv_dir" || return 1
    fi
    if [ ! -x "$venv_dir/bin/python" ]; then
        echo "No Python interpreter found in $venv_dir; check the existing directory." >&2
        return 1
    fi
    if ! "$venv_dir/bin/python" -c 'import importlib.metadata as m; assert m.version("alkaid") == "0.7.1"; import numpy; from alkaid.cmvm import cmvm_solve' >/dev/null 2>&1; then
        echo "Installing Alkaid in the isolated environment..."
        "$venv_dir/bin/python" -m pip install 'alkaid==0.7.1' || return 1
        "$venv_dir/bin/python" -c 'import numpy; from alkaid.cmvm import cmvm_solve' || return 1
    fi
    export RINA_ALKAID_PYTHON="$venv_dir/bin/python"
    echo "Alkaid worker Python: $RINA_ALKAID_PYTHON"
    echo "RINA_ALKAID_PYTHON is set for this shell. Source this script in each new terminal."
}

_rina_setup_alkaid
