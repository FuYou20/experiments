#!/bin/bash

# path to the config file
CONFIG=configs/main.yaml

# get time
CURRENT_TIME=$(date '+%Y-%m-%d %H:%M:%S')

cd ..

python3 models/main.py \
-f "${CONFIG}" \
-s "1" \
-t "${CURRENT_TIME}"
