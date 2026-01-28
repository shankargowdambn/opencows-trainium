#!/bin/bash
set -e

DOCKER_REPO=opencows-infer
DOCKER_IMAGE=$DOCKER_REPO:latest

# Build image
docker build -t $DOCKER_IMAGE .


# Run locally
docker run -p 8000:8000 $DOCKER_IMAGE