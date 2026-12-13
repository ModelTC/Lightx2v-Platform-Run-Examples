#!/bin/bash
set -eo pipefail

repo_path=/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
lightx2v_path=/data/nvme1/wangshankun/x2v_platform_profile/LightX2V
model_path=/data/nvme1/models/Wan2.2-T2V-A14B
config_path="${repo_path}/configs/nvidia/single/wan22_moe_a14b_t2v_480p_81f.json"

case_id=wan22_moe_a14b_t2v_480p_81f
model_id=Wan2.2-T2V-A14B
model_cls=wan2.2_moe
task=t2v
prompt="Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
negative_prompt="镜头晃动，色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
seed=42
result_ext=mp4
output_width=832
output_height=480
output_frames=81
infer_steps=40
offload_strategy=model+component:t5
reference_script="${lightx2v_path}/scripts/wan22/run_wan22_moe_t2v.sh"
world_size=1
parallel_strategy=single
save_output=1

run_group=single
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
source "${repo_path}/scripts/nvidia/nvidia_env.sh"

source "${repo_path}/scripts/lib/infer_runtime.sh"
source "${lightx2v_path}/scripts/base/base.sh"
export PROFILING_DEBUG_LEVEL="${INFER_PROFILE_LEVEL:-2}"
export LIGHTX2V_PROFILE_OPS=1

lightx2v_infer() {
    exec python -m lightx2v.infer \
        --model_cls "${model_cls}" \
        --task "${task}" \
        --model_path "${model_path}" \
        --config_json "${config_path}" \
        --prompt "${prompt}" \
        --negative_prompt "${negative_prompt}" \
        --seed "${seed}" \
        --save_result_path "${result_path}"
}

run_infer lightx2v_infer
