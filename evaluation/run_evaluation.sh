#!/usr/bin/env bash

# Run evaluation on 10 images
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
echo "$SCRIPT_DIR"
bash "$SCRIPT_DIR/clean_local_data.sh"

for ((i = 1; i <= 10; i++)); do
  pixi run render
done

pixi run pose_estimation
pixi run evaluation