#!/bin/bash
set -e

DOCKER_REPO=opencows-infer
DOCKER_IMAGE=$DOCKER_REPO:latest

apt update -y
apt install -y docker.io awscli


systemctl start docker
systemctl enable docker


# Pull image (replace with ECR later)
docker pull $DOCKER_IMAGE


# Run container
docker run -d \
--restart unless-stopped \
-p 8000:8000 \
-p 50051:50051 \
$DOCKER_IMAGE