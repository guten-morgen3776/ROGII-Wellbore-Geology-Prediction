#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-/root/rogii}"

mkdir -p "${PROJECT_ROOT}/OOF/kaggle_datasets" "${PROJECT_ROOT}/datasets_upload"

link_asset() {
  local source="$1"
  local target="$2"
  if [[ -e "${target}" || -L "${target}" ]]; then
    if [[ "$(readlink -f "${target}")" == "$(readlink -f "${source}")" ]]; then
      echo "OK existing ${target}"
      return
    fi
    echo "REFUSE: target already exists and points elsewhere: ${target}" >&2
    exit 2
  fi
  ln -s "${source}" "${target}"
  echo "LINK ${target} -> ${source}"
}

link_asset "${PACKAGE_ROOT}/deployment/assets/rogii-full249-a2-geo5-deploy-assets-v001" \
  "${PROJECT_ROOT}/OOF/kaggle_datasets/rogii-full249-a2-geo5-deploy-assets-v001"
link_asset "${PACKAGE_ROOT}/deployment/assets/rogii-fg2-nupf-geo5-deploy-assets-v001" \
  "${PROJECT_ROOT}/OOF/kaggle_datasets/rogii-fg2-nupf-geo5-deploy-assets-v001"
link_asset "${PACKAGE_ROOT}/deployment/assets/rogii-gsn-v351-infer-v001" \
  "${PROJECT_ROOT}/OOF/kaggle_datasets/rogii-gsn-v351-infer-v001"
link_asset "${PACKAGE_ROOT}/deployment/assets/rogii-cv609-d-geo5-deploy-assets-v001" \
  "${PROJECT_ROOT}/OOF/kaggle_datasets/rogii-cv609-d-geo5-deploy-assets-v001"
link_asset "${PACKAGE_ROOT}/deployment/assets/rogii-physical5fold-warp-arm-v001" \
  "${PROJECT_ROOT}/datasets_upload/rogii-physical5fold-warp-arm-v001"
link_asset "${PACKAGE_ROOT}/deployment/assets/rogii-physical5fold-cnn-sdf-v31" \
  "${PROJECT_ROOT}/datasets_upload/rogii-physical5fold-cnn-sdf-v31"

echo "Local inference asset layout is ready under ${PROJECT_ROOT}."
