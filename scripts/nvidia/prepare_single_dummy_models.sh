#!/bin/bash
set -eo pipefail

repo_path=/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
model_root=/data/nvme1/dummy_models

download_dummy() {
    python "${repo_path}/scripts/download_dummy_model.py" "$@"
}

download_dummy Wan-AI/Wan2.1-T2V-1.3B "${model_root}/Wan2.1-T2V-1.3B" \
    --metadata-only diffusion_pytorch_model.safetensors
download_dummy Wan-AI/Wan2.2-T2V-A14B "${model_root}/Wan2.2-T2V-A14B"
download_dummy gdhe17/Self-Forcing "${model_root}/Self-Forcing" \
    --skip-weight 'checkpoints/ode_init.pt' --skip-weight 'checkpoints/self_forcing_10s.pt' \
    --skip-weight 'checkpoints/self_forcing_gan.pt' --skip-weight 'checkpoints/self_forcing_sid*.pt'
download_dummy MiniMaxAI/MiniMax-H3 "${model_root}/MiniMax-H3" \
    --skip-weight 'FL2VA/*' --skip-weight 'Ref2VA/*' --skip-weight 'transformer_ref/*'
download_dummy lightx2v/Minimax-h3-Turbo "${model_root}/lightx2v/Minimax-h3-Turbo"
download_dummy Tongyi-MAI/Z-Image "${model_root}/Z-Image"
download_dummy Tongyi-MAI/Z-Image-Turbo "${model_root}/Z-Image-Turbo"
download_dummy Qwen/Qwen-Image-2512 "${model_root}/Qwen-Image-2512"
download_dummy meituan-longcat/LongCat-Image "${model_root}/LongCat-Image"
download_dummy Lightricks/LTX-2 "${model_root}/LTX-2" \
    --skip-weight 'ltx-*' --skip-weight 'text_encoder/diffusion_pytorch_model*'
download_dummy Lightricks/LTX-2.3 "${model_root}/LTX-2.3" \
    --skip-weight '*distill*' --skip-weight '*upsampler*'
download_dummy tencent/HunyuanVideo-1.5 "${model_root}/HunyuanVideo-1.5"
download_dummy Qwen/Qwen2.5-VL-7B-Instruct "${model_root}/HunyuanVideo-1.5/text_encoder/llm"
download_dummy google/byt5-small "${model_root}/HunyuanVideo-1.5/text_encoder/byt5-small" \
    --skip-weight flax_model.msgpack --skip-weight tf_model.h5
download_dummy --modelscope AI-ModelScope/Glyph-SDXL-v2 "${model_root}/HunyuanVideo-1.5/text_encoder/Glyph-SDXL-v2"
download_dummy tencent/Hunyuan3D-2.1 "${model_root}/Hunyuan3D-2.1" \
    --hunyuan3d-surface hunyuan3d-dit-v2-1/model.fp16.ckpt
download_dummy black-forest-labs/FLUX.2-dev "${model_root}/FLUX.2-dev" \
    --skip-weight ae.safetensors --skip-weight flux2-dev.safetensors
