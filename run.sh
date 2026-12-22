#!/bin/bash

set -a
source .env
set +a
./.venv/bin/python run.py
