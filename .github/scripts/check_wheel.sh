#!/usr/bin/env bash
# Run from the checkout after building dist/. Install only the wheel's declared dependencies.
set -euo pipefail

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
wheel=("$PWD"/dist/*.whl)
if [[ ${#wheel[@]} != 1 || ! -f ${wheel[0]} ]]; then
  echo 'Expected exactly one wheel in dist/' >&2
  exit 1
fi

cd "$work"
unset PYTHONPATH
python -m venv venv
venv/bin/python -m pip install --disable-pip-version-check --quiet "${wheel[0]}"
venv/bin/python -m pip check
venv/bin/a2a-adapter --help
venv/bin/python -I - <<'PY'
import asyncio

from a2a_adapter import CallableAdapter, build_agent_card

adapter = CallableAdapter(func=lambda inputs: inputs['message'].upper(), name='Uppercase')
assert asyncio.run(adapter.invoke('hello')) == 'HELLO'
assert build_agent_card(adapter).name == 'Uppercase'
PY
