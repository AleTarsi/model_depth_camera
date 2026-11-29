#!/usr/bin/env bash

if [[ -v POSE_ESTIMATION_DIR ]]; then
  rm -rf -- "${POSE_ESTIMATION_DIR}/local_data"
fi
if [[ -v SCENE_CONSTRUCTOR_DIR ]]; then
  rm -rf -- "${SCENE_CONSTRUCTOR_DIR}/local_data"
fi
if [[ -v EVALUATION_DIR ]]; then
  rm -rf -- "${EVALUATION_DIR}/local_data"
fi