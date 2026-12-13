#!/bin/bash
set -eo pipefail

repo_path=/data/Lightx2v-Platform-Run-Examples
lightx2v_path=/data/LightX2V
model_path=/data/nvme1/models/Hunyuan3D-2.1
config_path="${repo_path}/configs/metax/single/hunyuan3d_shape.json"
image_path=/data/nvme1/models/Hunyuan3D-2.1/assets/demo.png

case_id=hunyuan3d
model_id=Hunyuan3D-2.1
model_cls=hunyuan3d
task=i23d
prompt="Generate a 3D mesh from the Hunyuan3D demo image."
negative_prompt=""
seed=42
result_ext=glb
output_width=500
output_height=500
output_frames=1
infer_steps=50
offload_strategy=none
reference_script="${lightx2v_path}/scripts/hunyuan3d/run_hunyuan3d.sh"
world_size=1
parallel_strategy=single
save_output=1

run_group=single
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
source "${repo_path}/scripts/metax/metax_env.sh"

source "${repo_path}/scripts/lib/infer_runtime.sh"
source "${lightx2v_path}/scripts/base/base.sh"
export LIGHTX2V_PROFILE_OPS=1
export DTYPE=FP16
export SENSITIVE_LAYER_DTYPE=None
export PROFILING_DEBUG_LEVEL="${INFER_PROFILE_LEVEL:-2}"

lightx2v_infer() {
    exec python -m lightx2v.infer \
        --model_cls "${model_cls}" \
        --task "${task}" \
        --model_path "${model_path}" \
        --config_json "${config_path}" \
        --image_path "${image_path}" \
        --save_result_path "${result_path}" \
        --seed "${seed}"
}

run_infer lightx2v_infer
