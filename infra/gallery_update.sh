#!/bin/bash
set -e

GALLERY_VERSION=v0009
GALLERY_BUCKET=opencows-gallery

aws s3 sync s3://$GALLERY_BUCKET/versions/$GALLERY_VERSION/ s3://$GALLERY_BUCKET/current/