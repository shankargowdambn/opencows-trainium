#!/bin/bash
set -e

yum update -y

yum install -y git python3

python3 -m pip install --upgrade pip
pip3 install -r requirements.txt

# Pull code (replace with your repo URL)
git clone https://example.com/opencows-trainium.git
cd opencows-trainium

# Smoke test gate
pytest tests/smoke -v

# If this fails, instance will stop here

