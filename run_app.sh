#!/usr/bin/env bash
# Launch the Streamlit prototype using .venv, a system Streamlit install, or python3.
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import streamlit" >/dev/null 2>&1; then
  PY=".venv/bin/python"
elif command -v streamlit >/dev/null 2>&1; then
  exec streamlit run streamlit_app.py "$@"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import streamlit" >/dev/null 2>&1; then
  PY="python3"
else
  echo "Streamlit is not installed in the active Python environment."
  echo "Create the prototype environment with:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements-app.txt"
  echo "Then run: ./run_app.sh"
  exit 1
fi

exec "$PY" -m streamlit run streamlit_app.py "$@"
