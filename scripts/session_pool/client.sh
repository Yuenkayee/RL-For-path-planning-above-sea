#!/bin/sh
exec "${HELI_ENGINE_PYTHON:?}" "$(dirname "$0")/client.py" "$@"
