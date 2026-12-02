#!/usr/bin/env bash
# Train 3 cấu hình để so sánh công bằng trên cùng val (cùng seed, cùng số epoch).
set -euo pipefail
PY="${PY:-python}"
mkdir -p runs
"$PY" src/train.py --arch mobilenet_v3_large --name mnv3_zooaug            | tee runs/mnv3_zooaug.txt
"$PY" src/train.py --arch mobilenet_v3_large --name mnv3_noaug --no-zoo-aug | tee runs/mnv3_noaug.txt
"$PY" src/train.py --arch resnet18           --name r18_zooaug             | tee runs/r18_zooaug.txt
