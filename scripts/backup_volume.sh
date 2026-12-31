#!/bin/sh
set -eu
mkdir -p backup
docker run --rm -v models_data:/m:ro -v "$PWD/backup:/b" alpine tar czf /b/models.tgz -C /m .
