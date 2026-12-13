#!/bin/bash
set -eo pipefail

repo_path=/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
lightx2v_path=/data/nvme1/wangshankun/x2v_platform_profile/LightX2V
model_path=/data/nvme1/models/MiniMaxAI/MiniMax-H3
config_path="${repo_path}/configs/nvidia/dist_8/minimax_h3_t2v_720p_15s_sp8.json"

case_id=minimax_h3_t2v_720p_15s_sp8
model_id=MiniMax-H3
model_cls=minimax_h3
task=t2av
prompt="integrated_multimodal_description: A fox walks through a snowy pine forest at dawn. overall_soundscape: Soft wind, crunching snow, and distant birds. non_diegetic_music: Quiet warm strings."
negative_prompt=""
seed=42
result_ext=mp4
output_width=1280
output_height=704
output_frames=362
infer_steps=29
offload_strategy=block+component:text_encoder+vae
reference_script="${lightx2v_path}/scripts/minimax_h3/run_minimax_h3_t2av_parallel.sh"
world_size=8
parallel_strategy=sp8
save_output=1

run_group=dist_8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
source "${repo_path}/scripts/nvidia/nvidia_env.sh"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

source "${repo_path}/scripts/lib/infer_runtime.sh"
source "${lightx2v_path}/scripts/base/base.sh"
export LIGHTX2V_PROFILE_OPS=1
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=BF16
export PROFILING_DEBUG_LEVEL="${INFER_PROFILE_LEVEL:-2}"

lightx2v_infer() {
    exec torchrun --nnodes=1 \
        --nproc_per_node="${world_size}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${MASTER_PORT}" \
        -m lightx2v.infer \
        --model_cls "${model_cls}" \
        --model-variant fl2av \
        --task "${task}" \
        --model_path "${model_path}" \
        --config_json "${config_path}" \
        --prompt "${prompt}" \
        --seed "${seed}" \
        --save_result_path "${result_path}"
}

run_infer lightx2v_infer
