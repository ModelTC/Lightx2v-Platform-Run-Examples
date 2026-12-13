#!/bin/bash
set -eo pipefail

repo_path=/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
lightx2v_path=/data/nvme1/wangshankun/x2v_platform_profile/LightX2V
model_path=/data/nvme1/models/Z-Image
config_path="${repo_path}/configs/nvidia/dist_8/z_image_t2i_1664x928_cfg2_sp4.json"

case_id=z_image_t2i_1664x928_cfg2_sp4
model_id=Z-Image
model_cls=z_image
task=t2i
prompt='Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, red floral forehead pattern. Elaborate high bun, golden phoenix headdress, red flowers, beads. Holds round folding fan with lady, trees, bird. Neon lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. Soft-lit outdoor night background, silhouetted tiered pagoda (西安大雁塔), blurred colorful distant lights.'
negative_prompt=" "
seed=42
result_ext=png
output_width=1664
output_height=928
output_frames=1
infer_steps=50
offload_strategy=none
reference_script="${lightx2v_path}/lightx2v/models/runners/z_image/z_image_runner.py"
world_size=8
parallel_strategy=cfg2_sp4
save_output=1

run_group=dist_8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
source "${repo_path}/scripts/nvidia/nvidia_env.sh"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

source "${repo_path}/scripts/lib/infer_runtime.sh"
source "${lightx2v_path}/scripts/base/base.sh"
export LIGHTX2V_PROFILE_OPS=1
export PROFILING_DEBUG_LEVEL="${INFER_PROFILE_LEVEL:-2}"

lightx2v_infer() {
    exec torchrun --nnodes=1 \
        --nproc_per_node="${world_size}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${MASTER_PORT}" \
        -m lightx2v.infer \
        --model_cls "${model_cls}" \
        --task "${task}" \
        --model_path "${model_path}" \
        --config_json "${config_path}" \
        --prompt "${prompt}" \
        --negative_prompt "${negative_prompt}" \
        --seed "${seed}" \
        --aspect_ratio "16:9" \
        --size "${output_height}" "${output_width}" \
        --save_result_path "${result_path}"
}

run_infer lightx2v_infer
