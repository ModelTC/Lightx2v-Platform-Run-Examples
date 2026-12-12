#!/bin/bash
set -eo pipefail

repo_path=/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
lightx2v_path=/data/nvme1/wangshankun/x2v_platform_profile/LightX2V
model_path=/data/nvme1/dummy_models/Hunyuan3D-2.1
config_path="${repo_path}/configs/nvidia/single/hunyuan3d_shape.json"
shape_site_packages=/data/nvme1/wangshankun/x2v_platform_profile/hunyuan3d_runtime/shape_python

# Hunyuan3D-2.1 shape benchmark: image -> shape mesh (.glb)

run_group=single
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
source "${repo_path}/scripts/nvidia/nvidia_env.sh"

case_id=hunyuan3d
run_id="${RUN_ID:-$(date -u +"%Y%m%dT%H%M%SZ")_$$}"
export LOG_DIR="${LOG_DIR:-${log_root}/${case_id}/${run_id}}"
export LOG_FILE="${LOG_FILE:-${LOG_DIR}/run.log}"
source "${repo_path}/scripts/logging.sh"

echo "case_id: ${case_id}"
echo "run_id: ${run_id}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

source "${lightx2v_path}/scripts/base/base.sh"
export LIGHTX2V_PROFILE_OPS=1
export DTYPE=FP16

image_path=/data/nvme0/wangyingrui/Hunyuan3D-2.1/assets/demo.png
output_dir="${repo_path}/results/nvidia/infer/single/hunyuan3d"
mesh_path="${output_dir}/demo.glb"

mkdir -p "${output_dir}"

echo "=== Shape generation ==="
PYTHONPATH="${shape_site_packages}:${PYTHONPATH}" \
python -m lightx2v.infer \
    --model_cls hunyuan3d \
    --task i23d \
    --model_path "${model_path}" \
    --config_json "${config_path}" \
    --image_path "${image_path}" \
    --save_result_path "${mesh_path}" \
    --seed 42

echo "Saved mesh: ${mesh_path}"
echo "Log saved to: ${LOG_FILE}"
