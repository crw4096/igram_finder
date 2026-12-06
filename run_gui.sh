#!/usr/bin/env bash
# Launch the igram_finder GUI inside the project virtual environment.
set -euo pipefail

# Which GUI to run:
#   qt  — igram_finder_qt.py   (PySide6; the default)
#   tk  — igram_finder_gui.py  (Tkinter; deprecated, kept for now)
# Can be overridden for one run with:  IGRAM_GUI=tk ./run_gui.sh
GUI="${IGRAM_GUI:-qt}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/venv"

case "$GUI" in
    qt) SCRIPT="igram_finder_qt.py" ;;
    tk) SCRIPT="igram_finder_gui.py" ;;
    *)  echo "Unknown GUI '$GUI' (expected 'qt' or 'tk')" >&2; exit 1 ;;
esac

if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "Virtual environment not found at $VENV"
    echo "Create it with:  python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

source "$VENV/bin/activate"
exec python "$SCRIPT_DIR/$SCRIPT" "$@"
