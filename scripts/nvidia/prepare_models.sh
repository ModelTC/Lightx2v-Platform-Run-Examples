#!/bin/bash
set -eo pipefail

model_root=/data/nvme1/models

hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir "${model_root}/Wan2.1-T2V-1.3B"
hf download Wan-AI/Wan2.2-T2V-A14B --local-dir "${model_root}/Wan2.2-T2V-A14B"
hf download MiniMaxAI/MiniMax-H3 --local-dir "${model_root}/MiniMaxAI/MiniMax-H3" \
    --exclude 'FL2VA/*' 'Ref2VA/*' 'transformer_ref/*'
hf download Tongyi-MAI/Z-Image --local-dir "${model_root}/Z-Image"
hf download Qwen/Qwen-Image-2512 --local-dir "${model_root}/Qwen-Image-2512"
hf download meituan-longcat/LongCat-Image --local-dir "${model_root}/LongCat-Image"

hf download tencent/HunyuanVideo-1.5 --local-dir "${model_root}/HunyuanVideo-1.5" \
    --include 'config.json' 'scheduler/*' 'vae/*' 'transformer/480p_t2v/*' 'transformer/720p_t2v/*'
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "${model_root}/HunyuanVideo-1.5/text_encoder/llm"
hf download google/byt5-small --local-dir "${model_root}/HunyuanVideo-1.5/text_encoder/byt5-small" \
    --exclude flax_model.msgpack tf_model.h5
modelscope download --model AI-ModelScope/Glyph-SDXL-v2 --local_dir "${model_root}/HunyuanVideo-1.5/text_encoder/Glyph-SDXL-v2"

hf download tencent/Hunyuan3D-2.1 --local-dir "${model_root}/Hunyuan3D-2.1" \
    --include 'hunyuan3d-dit-v2-1/*' 'hunyuan3d-vae-v2-1/*'
modelscope download --model black-forest-labs/FLUX.2-dev --local_dir "${model_root}/FLUX.2-dev" \
    --exclude 'ae.safetensors' 'flux2-dev.safetensors'

hf download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir "${model_root}/Self-Forcing"
hf download lightx2v/Minimax-h3-Turbo minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
    --local-dir "${model_root}/lightx2v/Minimax-h3-Turbo"
