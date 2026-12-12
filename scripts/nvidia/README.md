# NVIDIA CUDA 离线推理

## H100 算力基准与 MFU

本项目统一按 **NVIDIA H100 80GB HBM3 单卡 990 TOPS** 计算 Pipeline MFU。八卡合计 **7,920 TOPS**。1 TOPS 表示每秒执行 10¹² 次运算。后续 H100 测试沿用此基准。

| 执行方式 | 参与卡数 N | 理论算力 | Pipeline MFU |
| --- | ---: | ---: | --- |
| `single` | 1 | 990 TOPS | 整机实测 TOPS ÷ 990 |
| `dist_8`（SP8、TP8、CFG2×SP4） | 8 | 7,920 TOPS | 整机实测 TOPS ÷ 7,920 |

1. 在同一次运行的 `run.log` 中读取各 rank 的 `[Pipeline] ops=`，每个 rank 计一次，求和得到总运算量 `O`。汇总前确认记录数与卡数一致。
2. 从 `run.json` 读取 `metrics.profile_seconds.pipeline` 作为耗时 `t`（秒）。多卡使用最慢 rank 的 `RUN pipeline` 耗时。Hunyuan3D 从 `run.log` 直接读取该字段。
3. 整机实测 TOPS = `O / (t × 10¹²)`，平均每卡 TOPS = `整机实测 TOPS / N`。**MFU = 平均每卡 TOPS / 990 × 100%**。用原始数值计算，最后再四舍五入。

例如，MiniMax H3 720p TP8 的 8 个 rank 合计 212,729,208,198,275,072 次运算，Pipeline 耗时 104.903443 秒。整机吞吐为 2,027.86 TOPS，平均每卡 253.48 TOPS，MFU 为 **25.60%**。

该指标按 LightX2V 计数器覆盖的 Pipeline 运算量计算，包含实际执行的注意力头补齐等开销。单步耗时单独统计，使用各步最慢 rank 的 `infer_main` 耗时求平均。遇到 `non-sync` 日志时，使用 CUDA Event 补测 GPU 耗时。

## Dummy 模型

单卡和八卡测试脚本均使用 `/data/nvme1/dummy_models` 下的模型目录。准备脚本会下载模型仓库中的配置、tokenizer、索引及其它资源，保留原有相对路径，再在各 checkpoint 的原文件名下生成用于性能测试的 dummy 文件。
下载器需要 `huggingface_hub`、`requests` 和 `filelock`。生成 PyTorch ZIP 文件需要 PyTorch。使用 `--from-config` 时还需要相应的 `diffusers` 或 `transformers` 模型实现。

```bash
bash scripts/nvidia/prepare_single_dummy_models.sh
bash scripts/nvidia/infer/single/run_wan21_1_3b_t2v_480p_81f.sh
```

也可以分两次准备单个模型。第一条命令下载资源并创建空权重文件，第二条命令读取 checkpoint 元数据并填充空文件。支持使用 `--revision` 固定上游版本，建议不同版本使用各自的输出目录。

```bash
python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B --prepare-only
python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B --metadata-only diffusion_pytorch_model.safetensors
```

- `--metadata-only` 接受仓库内的路径或 glob，输出 LightX2V 的 `_tensor_meta` 格式。对应推理配置启用 `dummy_model` 后，加载器按记录的形状分配随机张量。
- 默认模式生成原加载器可读的稀疏零值 checkpoint，支持 safetensors 和 PyTorch ZIP。保留张量名称、形状、类型与 safetensors 的附加元数据，磁盘空间以 `du` 为准。
- `--skip-weight` 为用例未使用的权重变体保留空文件。`--weight-pattern` 可补充需要按权重处理的文件名或 glob。生成过程保留输出目录中已存在的非空 checkpoint。
- 普通 Wan 2.1 和 Self-Forcing 共用 `Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors` 的 dummy 元数据。
- MiniMax H3 使用 `MiniMaxAI/MiniMax-H3` 仓库的文本生成组件。`FL2VA/`、`Ref2VA/` 和 `transformer_ref/` 下的备用权重保留为空文件。
- FLUX.2-dev 的在线准备需要对应 Hugging Face 仓库权限。已有组件配置和分片索引时，可以离线生成三个组件的 dummy safetensors。
- Hunyuan3D 单卡用例执行几何阶段并保存 GLB。准备时使用 `--hunyuan3d-surface` 给形状 VAE 写入少量合成参数，使输出包含可导出的几何表面。

```bash
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/transformer /data/nvme1/dummy_models/FLUX.2-dev/transformer
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/text_encoder /data/nvme1/dummy_models/FLUX.2-dev/text_encoder
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/vae /data/nvme1/dummy_models/FLUX.2-dev/vae
```

## 推理用例

本目录提供 NVIDIA CUDA 推理入口。

- `infer/single/` 包含 14 个单卡用例。
- `infer/dist_8/` 包含 10 个八卡用例，覆盖 SP8、TP8 和 CFG2×SP4。

推理入口固定使用以下本机资源。

| 资源 | 路径 |
| --- | --- |
| Examples 项目 | `/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples` |
| LightX2V 项目 | `/data/nvme1/wangshankun/x2v_platform_profile/LightX2V` |
| 模型目录 | `/data/nvme1/dummy_models` |
| 单卡配置 | `configs/nvidia/single/` |
| 八卡配置 | `configs/nvidia/dist_8/` |

所有用例的推理配置均使用 `torch_sdpa` 和 10 步。SP8 使用 Ulysses 在 rank 间交换序列和注意力头，由 `torch_sdpa` 执行注意力计算。所有入口启用 `LIGHTX2V_PROFILE_OPS=1`，推理日志记录各进程的算子运算量。

### Wan 2.1 1.3B 八卡依赖

三个平台都需要配套的 LightX2V 引擎支持以下两个配置项。实现位于独立的 LightX2V 仓库，部署时请核对引擎版本。该模型有 12 个注意力头，每头 128 维，8 张卡无法均分完整的头。

- SP8 使用 `parallel.wan_pad_attention_heads`。Ulysses 通信前将 Q、K、V 的头数从 12 补到 16，注意力计算后裁回 12 个头。统计的运算量包含补齐开销。
- TP8 使用 `parallel.wan_uneven_attention_heads`，需要 `dummy_model=true`。前四个 rank 各分到 2 个头，其余 rank 各分到 1 个头。引擎按完整头切分 dummy 权重，RMSNorm 按全局 1536 维计算。各卡计算量不均，解读耗时时需考虑这一点。

### 单卡用例

| NVIDIA 单卡用例 | 实际分辨率 | 帧数 | `infer/single/` 脚本 |
| --- | --- | --- | --- |
| Wan 2.1 1.3B 480p | 832×480 | 81 | `run_wan21_1_3b_t2v_480p_81f.sh` |
| Wan 2.1 1.3B 720p | 1280×720 | 81 | `run_wan21_1_3b_t2v_720p_81f.sh` |
| Wan 2.1 1.3B Self-Forcing 480p | 832×480 | 81 | `run_wan21_1_3b_self_forcing_t2v_480p_81f.sh` |
| Wan 2.1 1.3B Self-Forcing 720p | 1280×720 | 81 | `run_wan21_1_3b_self_forcing_t2v_720p_81f.sh` |
| MiniMax H3 480p，约 15 秒 | 832×480 | 362 | `run_minimax_h3_t2v_480p_15s.sh` |
| MiniMax H3 720p，约 15 秒 | 1280×704 | 362 | `run_minimax_h3_t2v_720p_15s.sh` |
| HunyuanVideo 1.5 480p | 848×480 | 121 | `run_hunyuan_video_15_t2v_480p_121f.sh` |
| HunyuanVideo 1.5 720p | 1264×720 | 121 | `run_hunyuan_video_15_t2v_720p_121f.sh` |
| LTX-2.3 音频生视频 | 768×512 | 81 | `run_ltx2_3_22b_dev_s2v_768x512_81f.sh` |
| Hunyuan3D 几何生成 | 500×500 输入图 | — | `run_hunyuan3d.sh` |
| FLUX.2-dev 文生图 | 1344×768 | 1 | `run_flux2_dev_t2i_1344x768.sh` |
| LongCat-Image 文生图 | 1344×768 | 1 | `run_longcat_image_t2i_1344x768.sh` |
| Qwen-Image-2512 文生图 | 1664×928 | 1 | `run_qwen_image_2512_t2i_1664x928.sh` |
| Z-Image-Turbo 文生图 | 1664×928 | 1 | `run_z_image_turbo_t2i_1664x928.sh` |

MiniMax H3 使用原生 `t2av` 文本入口生成视频与音频。原生画布宽高须为 32 的倍数，帧数须满足 `17n+5`。两个用例使用 24 FPS，362 帧约为 15.08 秒。

入口默认使用一张 GPU 或 GPU 0–7。可以通过
`CUDA_VISIBLE_DEVICES` 映射到其它数量匹配的物理卡。

```bash
cd /data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples

# 单卡
bash scripts/nvidia/infer/single/run_wan21_1_3b_t2v_480p_81f.sh
```

## 八卡性能测试用例

| 模型与任务 | 实际分辨率 | 帧数 | 并行方式 |
| --- | --- | ---: | --- |
| FLUX.2-dev 文生图 | 1344×768 | 1 | SP8、TP8 |
| MiniMax H3 480p，约 15 秒 | 832×480 | 362 | SP8、TP8 |
| MiniMax H3 720p，约 15 秒 | 1280×704 | 362 | SP8、TP8 |
| Wan 2.1 1.3B 文生视频，约 5 秒 | 832×480 | 81 | SP8、TP8 |
| Qwen-Image-2512 文生图 | 1664×928 | 1 | CFG2×SP4 |
| LongCat-Image 文生图 | 1344×768 | 1 | CFG2×SP4 |

FLUX.2-dev SP8 通过 `unload_modules` 按推理阶段装载和释放组件，降低八个 rank 同时锁页保留权重的主机内存开销。

从 Examples 根目录执行对应入口。

```bash
bash scripts/nvidia/infer/dist_8/run_flux2_dev_t2i_1344x768_sp8.sh
bash scripts/nvidia/infer/dist_8/run_flux2_dev_t2i_1344x768_tp8.sh
bash scripts/nvidia/infer/dist_8/run_minimax_h3_t2v_480p_15s_sp8.sh
bash scripts/nvidia/infer/dist_8/run_minimax_h3_t2v_480p_15s_tp8.sh
bash scripts/nvidia/infer/dist_8/run_minimax_h3_t2v_720p_15s_sp8.sh
bash scripts/nvidia/infer/dist_8/run_minimax_h3_t2v_720p_15s_tp8.sh
bash scripts/nvidia/infer/dist_8/run_wan21_1_3b_t2v_480p_81f_sp8.sh
bash scripts/nvidia/infer/dist_8/run_wan21_1_3b_t2v_480p_81f_tp8.sh
bash scripts/nvidia/infer/dist_8/run_qwen_image_2512_t2i_1664x928_cfg2_sp4.sh
bash scripts/nvidia/infer/dist_8/run_longcat_image_t2i_1344x768_cfg2_sp4.sh
```

图像和视频用例完整执行文本编码、DiT 和 VAE，且不保存最终 PNG 或 MP4。
Hunyuan3D 单卡用例读取 `/data/nvme0/wangyingrui/Hunyuan3D-2.1/assets/demo.png`，只执行几何阶段并保存 GLB。
每次运行的日志和结构化记录保存在：

```text
logs/nvidia/infer/single|dist_8/<case_id>/<run_id>/
```
