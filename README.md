# LightX2V Platform Run Examples

本分支用于在 **NVIDIA CUDA、沐曦 MetaX C500、寒武纪 MLU590** 上运行 [LightX2V](https://github.com/ModelTC/LightX2V) 离线性能测试。每个平台提供 **14 个单卡用例和 10 个八卡用例**，共 72 个 Shell 入口和 72 份 JSON 配置。

各模型按对应示例设置采样步数，在加载 LightX2V 的 `base.sh` 后设置 `LIGHTX2V_PROFILE_OPS=1`。使用真实权重测量推理耗时和算子运算量，保存生成结果用于画质检查。单卡直接运行推理，八卡通过 `torchrun` 处理同一个样本，无需启动 HTTP 服务。

| 平台 | 单卡入口 | 八卡入口 | 推理配置 | Attention |
| --- | --- | --- | --- | --- |
| [NVIDIA CUDA](scripts/nvidia/README.md) | [single](scripts/nvidia/infer/single/) | [dist_8](scripts/nvidia/infer/dist_8/) | [configs/nvidia](configs/nvidia/) | `torch_sdpa` |
| [沐曦 MetaX C500](scripts/metax/README.md) | [single](scripts/metax/infer/single/) | [dist_8](scripts/metax/infer/dist_8/) | [configs/metax](configs/metax/) | `metax_flash_attn2` |
| [寒武纪 MLU590](scripts/mlu/README.md) | [single](scripts/mlu/infer/single/) | [dist_8](scripts/mlu/infer/dist_8/) | [configs/mlu](configs/mlu/) | `mlu_flash_attn` |

首次运行可从 [Wan2.1 单卡示例](#首次运行) 开始。完整用例见 [单样本单卡推理](#单样本单卡推理) 和 [单样本八卡推理](#单样本八卡推理)。运行后可查看 [日志与性能指标](#日志与性能指标)。

旧版 H100 记录使用占位权重，不能作为当前真实权重的测试结果。沐曦和寒武纪目前只完成脚本和配置的静态检查，尚未在对应硬件上验证。

## 目录结构

```text
.
├── configs/
│   ├── nvidia/                         # single/ 和 dist_8/
│   ├── metax/                          # single/ 和 dist_8/
│   └── mlu/                            # single/ 和 dist_8/
├── scripts/
│   ├── download_dummy_model.py         # 下载非权重资源并在本地构造占位权重
│   ├── nvidia/
│   │   ├── prepare_models.sh           # 真实权重
│   │   ├── prepare_single_dummy_models.sh  # 独立的 dummy 目录
│   │   └── infer/
│   │       ├── single/                 # 每个平台 14 个单卡脚本
│   │       └── dist_8/                 # 每个平台 10 个八卡脚本
│   ├── metax/
│   │   ├── infer/                      # single/ 和 dist_8/
│   │   ├── run_infer_suite.py          # 顺序执行与断点恢复
│   │   └── run_single_parallel_benchmark.py
│   ├── mlu/
│   │   ├── infer/                      # single/ 和 dist_8/
│   │   └── run_infer_suite.py
│   ├── lib/infer_runtime.sh            # 公共预检、进程管理、日志归档
│   ├── preflight_infer.py              # 检查模型、配置、输入和并行规模
│   └── run_record.py                   # 生成 run.json 并解析性能指标
├── logs/                               # 运行日志和套件汇总，不提交到 Git
└── results/                            # Hunyuan3D 网格等运行产物，不提交到 Git
```

仓库还保留 [昇腾推理脚本](scripts/ascend/infer/) 和 [昇腾配置](configs/ascend_npu/)。原有全量权重及服务测试见 [旧版 README](https://github.com/ModelTC/Lightx2v-Platform-Run-Examples/blob/3374976a6cf9b90fe13729f9f3a1c0fc47d5bd81/README.md)。沐曦和寒武纪的部分旧服务入口仍引用已移除的离线用例。

## 使用前准备

各入口在脚本开头写明固定路径。更换部署目录时，同步修改脚本路径、批量工具中的项目根目录、Self-Forcing 的 DiT 路径和 MiniMax H3 的 LoRA 路径。

| 资源 | NVIDIA | 沐曦、寒武纪 |
| --- | --- | --- |
| Examples 项目 | `/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples` | `/data/Lightx2v-Platform-Run-Examples` |
| LightX2V 主项目 | `/data/nvme1/wangshankun/x2v_platform_profile/LightX2V` | `/data/LightX2V` |
| 真实模型根目录 | `/data/nvme1/models` | `/data/nvme1/models` |
| Hunyuan3D 输入图 | `/data/nvme1/models/Hunyuan3D-2.1/assets/demo.png` | `/data/nvme1/models/Hunyuan3D-2.1/assets/demo.png` |

1. 在对应硬件环境中安装 LightX2V 及平台依赖，确认能导入 `lightx2v`。八卡用例还需要 `torchrun` 和可用的多卡通信环境。
2. 批量下载需要 Hugging Face CLI（`hf`）和 ModelScope CLI（`modelscope`）。
3. NVIDIA 和沐曦通过 `CUDA_VISIBLE_DEVICES` 选择设备，寒武纪使用 `MLU_VISIBLE_DEVICES`。单卡默认使用 0 号卡，NVIDIA 的 Hunyuan3D 默认使用 7 号卡。八卡默认使用 0–7。

### 首次运行

在 NVIDIA 机器上下载 Wan2.1 1.3B 并运行单卡用例。

```bash
cd /data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir /data/nvme1/models/Wan2.1-T2V-1.3B
bash scripts/nvidia/infer/single/run_wan21_1_3b_t2v_480p_81f.sh
```

### 批量准备真实权重

三个平台共用相同的目录结构。运行 `bash scripts/nvidia/prepare_models.sh` 下载单卡与八卡所需的模型。请使用独立的真实权重目录，避免混入旧版占位文件。

- Self-Forcing 复用 Wan2.1 1.3B 的 T5 和 VAE，DiT 使用 `Self-Forcing/checkpoints/self_forcing_dmd.pt`，每个分块按原例的时间步序列去噪 4 次。Wan2.2 使用 T2V-A14B 的高噪声与低噪声两套权重。
- MiniMax H3 使用 `MiniMaxAI/MiniMax-H3` 下的 T2AV 组件。单卡使用 8 步 Euler 和 v1.2 FL2V Turbo LoRA，八卡使用原版并行配置的 29 步。
- LightX2V 只提供 Z-Image Turbo 示例，基础版按模型说明使用 50 步和 CFG 4。
- HunyuanVideo 1.5 仅下载 480p 和 720p 的 T2V 模型，另准备 Qwen2.5-VL、ByT5 和 Glyph。Hunyuan3D 仅下载几何生成组件，输入图需另放在上表所列位置。
- FLUX.2-dev 使用 ModelScope 上的 Diffusers 分片，无需根目录下重复的单文件权重。

### 可选的 dummy 权重

仅测性能时，可运行 `bash scripts/nvidia/prepare_single_dummy_models.sh`。它保留旧版 LTX 和 Z-Image-Turbo 的准备方式，也支持 Wan2.2、Z-Image 和当前用例的附加权重。数据写入 `/data/nvme1/dummy_models`，不会切换默认测试入口。请勿将此目录与真实权重目录混用。

[下载器](scripts/download_dummy_model.py) 需要 `huggingface_hub`、`requests`、`filelock` 和 PyTorch。它下载非权重文件并保留目录结构，通过 HTTP Range 读取权重元数据，默认在本地构造稀疏零值权重。以 Wan2.1 为例，可分两步准备。

```bash
python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B --prepare-only
python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B --metadata-only diffusion_pytorch_model.safetensors
```

第一步创建空权重文件，第二步为 DiT 写入张量元数据并构造其他组件。使用该 DiT 时，在独立的配置副本中设置 `dummy_model=true`，将 `dit_original_ckpt` 指向该文件，将 `t5_original_ckpt`、`vae_path` 设为空字符串。启动时传入对应的 dummy 模型目录和配置副本。MiniMax H3 的 dummy 模型沿用 `dummy_models/MiniMax-H3` 路径，使用 LoRA 时也要调整配置中的路径。

如果 FLUX.2-dev 的远程仓库需要授权，已有组件配置和分片索引时可用 `--from-config` 离线构造。对 `transformer`、`text_encoder` 和 `vae` 分别执行以下示例中的命令，并安装相应的 Diffusers 或 Transformers 依赖。

```bash
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/transformer /data/nvme1/dummy_models/FLUX.2-dev/transformer
```

## 单样本单卡推理

三平台的脚本名一致。入口位于 `scripts/<平台>/infer/single/`，对应配置位于 `configs/<平台>/single/`。通常 `run_<case_id>.sh` 对应 `<case_id>.json`，Hunyuan3D 使用 `hunyuan3d_shape.json`。表内尺寸按宽×高排列，CPU offload 以各平台 JSON 配置为准。

| 用例 | 目标规格 | 步数 | CPU offload | 入口脚本 |
| --- | --- | ---: | --- | --- |
| Wan2.1 T2V 1.3B | 832×480，81 帧 | 50 | 无 | `run_wan21_1_3b_t2v_480p_81f.sh` |
| Wan2.1 T2V 1.3B | 1280×720，81 帧 | 50 | 无 | `run_wan21_1_3b_t2v_720p_81f.sh` |
| Wan2.1 Self-Forcing 1.3B | 832×480，81 帧 | 4/分块 | 无 | `run_wan21_1_3b_self_forcing_t2v_480p_81f.sh` |
| Wan2.1 Self-Forcing 1.3B | 1280×720，81 帧 | 4/分块 | 无 | `run_wan21_1_3b_self_forcing_t2v_720p_81f.sh` |
| MiniMax H3 480p | 832×480，362 帧 | 8 | DiT block、文本编码器、VAE | `run_minimax_h3_t2v_480p_15s.sh` |
| MiniMax H3 720p | 1280×704，362 帧 | 8 | DiT block、文本编码器、VAE | `run_minimax_h3_t2v_720p_15s.sh` |
| HunyuanVideo 1.5 T2V | 848×480，121 帧 | 50 | NVIDIA、沐曦卸载 Qwen2.5-VL | `run_hunyuan_video_15_t2v_480p_121f.sh` |
| HunyuanVideo 1.5 T2V | 1264×720，121 帧 | 50 | NVIDIA、沐曦卸载 Qwen2.5-VL | `run_hunyuan_video_15_t2v_720p_121f.sh` |
| Wan2.2 T2V A14B | 832×480，81 帧 | 40 | DiT model、T5 | `run_wan22_moe_a14b_t2v_480p_81f.sh` |
| FLUX.2-dev T2I | 1344×768 | 50 | NVIDIA、沐曦用 block，寒武纪用 model 并卸载 Mistral3 | `run_flux2_dev_t2i_1344x768.sh` |
| Qwen-Image-2512 T2I | 1664×928 | 50 | 仅沐曦卸载 DiT 和 Qwen2.5-VL | `run_qwen_image_2512_t2i_1664x928.sh` |
| LongCat-Image T2I | 1344×768 | 50 | 无 | `run_longcat_image_t2i_1344x768.sh` |
| Z-Image T2I | 1664×928 | 50 | 无 | `run_z_image_t2i_1664x928.sh` |
| Hunyuan3D 2.1 I23D | 500×500 输入图，输出 GLB | 50 | 无 | `run_hunyuan3d.sh` |

MiniMax H3 的文件名沿用 `t2v`，实际调用 `t2av` 生成音视频。两个分辨率均为 24 FPS，362 帧约为 15.08 秒。模型要求宽高为 32 的倍数，720p 档实际使用 1280×704。Hunyuan3D 只运行几何生成阶段，跳过贴图。

NVIDIA 的 Qwen-Image-2512 单卡脚本将 `offload_strategy` 标记为 `model+component:qwen25vl`，但传给引擎的 [JSON 配置](configs/nvidia/single/qwen_image_2512_t2i_1664x928.json) 关闭了 `cpu_offload` 和 `qwen25vl_cpu_offload`。对比该用例时请以实际配置为准。

## 单样本八卡推理

`scripts/<平台>/infer/dist_8/` 和 `configs/<平台>/dist_8/` 各有 10 个文件。每个平台均包含 4 个 SP8、4 个 TP8 和 2 个 CFG2×SP4 用例。SP8 使用 Ulysses 序列并行，TP8 使用张量并行，CFG2×SP4 将两个 CFG 分支分别放在两个四卡序列并行组中。

| 模型 | 并行策略 | 目标规格 | 入口脚本 |
| --- | --- | --- | --- |
| FLUX.2-dev T2I | SP8 | 1344×768 | `run_flux2_dev_t2i_1344x768_sp8.sh` |
| FLUX.2-dev T2I | TP8 | 1344×768 | `run_flux2_dev_t2i_1344x768_tp8.sh` |
| MiniMax H3 480p | SP8 | 832×480，362 帧 | `run_minimax_h3_t2v_480p_15s_sp8.sh` |
| MiniMax H3 480p | TP8 | 832×480，362 帧 | `run_minimax_h3_t2v_480p_15s_tp8.sh` |
| MiniMax H3 720p | SP8 | 1280×704，362 帧 | `run_minimax_h3_t2v_720p_15s_sp8.sh` |
| MiniMax H3 720p | TP8 | 1280×704，362 帧 | `run_minimax_h3_t2v_720p_15s_tp8.sh` |
| Wan2.1 T2V 1.3B | SP8 | 832×480，81 帧 | `run_wan21_1_3b_t2v_480p_81f_sp8.sh` |
| Wan2.1 T2V 1.3B | TP8 | 832×480，81 帧 | `run_wan21_1_3b_t2v_480p_81f_tp8.sh` |
| Qwen-Image-2512 T2I | CFG2×SP4 | 1664×928 | `run_qwen_image_2512_t2i_1664x928_cfg2_sp4.sh` |
| Z-Image T2I | CFG2×SP4 | 1664×928 | `run_z_image_t2i_1664x928_cfg2_sp4.sh` |

FLUX.2-dev 的 SP8 使用 `unload_modules` 分阶段加载和释放组件，TP8 则卸载 Mistral3 和 VAE。MiniMax H3 的 SP8 和 TP8 均启用 DiT block、文本编码器和 VAE 的 CPU offload。其余八卡用例关闭 CPU offload。

**Wan2.1 1.3B 八卡需要配套的 LightX2V 引擎。** 模型有 12 个注意力头，无法均分到 8 张卡。以下逻辑由独立的 LightX2V 仓库实现，部署时需要确认引擎支持这两个配置项。

- SP8 使用 `parallel.wan_pad_attention_heads`。通信前将头数从 12 补到 16，注意力计算完成后裁回 12 个头。算子统计包含补齐开销。
- TP8 使用 `parallel.wan_uneven_attention_heads` 和 `parallel.tp_load_mode=local`。前四张卡各处理 2 个头，后四张卡各处理 1 个头。权重按完整的头分片，RMSNorm 仍按全局 1536 维计算。各卡负载不同。

例如，在 NVIDIA 机器上对比 FLUX.2-dev 的 SP8 与 TP8。

```bash
cd /data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
bash scripts/nvidia/infer/dist_8/run_flux2_dev_t2i_1344x768_sp8.sh
bash scripts/nvidia/infer/dist_8/run_flux2_dev_t2i_1344x768_tp8.sh
```

在沐曦和寒武纪机器上，从各自的 Examples 项目根目录选择对应命令。

- 沐曦 C500 运行 `bash scripts/metax/infer/dist_8/run_minimax_h3_t2v_720p_15s_sp8.sh`。
- 寒武纪 MLU590 运行 `bash scripts/mlu/infer/dist_8/run_qwen_image_2512_t2i_1664x928_cfg2_sp4.sh`。

## 批量执行与断点恢复

沐曦和寒武纪提供顺序执行套件。每个平台默认按清单执行全部 24 个用例，每个用例运行一次。启动器会打印 `suite_id`、后台进程 PID、日志和状态文件路径。NVIDIA 使用上表中的独立脚本逐项运行。

| 操作 | 沐曦 C500 | 寒武纪 MLU590 |
| --- | --- | --- |
| 后台运行全部用例 | `bash scripts/metax/run_all_detached.sh` | `bash scripts/mlu/run_all_detached.sh` |
| 只跑单卡 | `bash scripts/metax/run_all_detached.sh --scope single` | `bash scripts/mlu/run_all_detached.sh --scope single` |
| 只跑八卡 | `bash scripts/metax/run_all_detached.sh --scope multi` | `bash scripts/mlu/run_all_detached.sh --scope multi` |
| 恢复已有套件 | `bash scripts/metax/resume_detached.sh <suite_id>` | `bash scripts/mlu/resume_detached.sh <suite_id>` |

新套件可重复传入 `--only <case_id>` 选择用例，去掉脚本名的 `run_` 前缀和 `.sh` 后缀即可得到 `case_id`。下面的命令在沐曦上先预览八卡清单，再对 MiniMax H3 480p 的 SP8 和 TP8 各运行两次。

```bash
cd /data/Lightx2v-Platform-Run-Examples
python scripts/metax/run_infer_suite.py --scope multi --dry-run

bash scripts/metax/run_all_detached.sh \
    --only minimax_h3_t2v_480p_15s_sp8 \
    --only minimax_h3_t2v_480p_15s_tp8 \
    --repetitions 2
```

沐曦另有 [单卡并发工具](scripts/metax/run_single_parallel_benchmark.py)，可将 14 个独立单卡用例分配到 8 张卡上，每个用例执行两次。寒武纪可用 `bash scripts/mlu/auto_resume_detached.sh <suite_id> [controller_pid]` 等待现有进程退出后再恢复。

## 日志与性能指标

普通用例由 [公共运行脚本](scripts/lib/infer_runtime.sh) 归档。图像和视频用例保存到 `results/<平台>/infer/<运行目录>/<case_id>/<run_id>/output.png` 或同目录的 `output.mp4`。下面的 `<平台>` 为 `nvidia`、`metax` 或 `mlu`，`<运行目录>` 为 `single` 或 `dist_8`。

```text
logs/<平台>/infer/<运行目录>/<case_id>/<run_id>/
├── run.log                   # 命令、原始输出和算子统计
└── run.json                  # 配置、版本、运行状态和耗时

logs/<平台>/infer/suites/<suite_id>/    # 沐曦、寒武纪顺序执行套件
├── controller.log
├── suite.json                # 各次尝试和断点恢复状态
├── second_run_results.md
└── second_run_results.json
```

套件汇总文件名固定为 `second_run_results.*`，内容取每个用例的**最后一轮**。默认只有一轮，设置 `--repetitions 2` 时汇总第二轮。

| 指标 | 位置 | 含义 |
| --- | --- | --- |
| 端到端耗时 | `run.json` → `metrics.wall_seconds` | 本次运行的总耗时，包含进程启动和模型加载等开销 |
| 推理耗时 | `run.json` → `metrics.profile_seconds.pipeline` | LightX2V 的 `RUN pipeline` 耗时，多卡取各 rank 最大值 |
| 首步耗时 | `run.json` → `metrics.dit_first_step_seconds` | 首个有效同步 DiT 步骤的耗时 |
| 稳态单步耗时 | `run.json` → `metrics.dit_steady_state_seconds` | 每步取最慢 rank，再去掉第一步，对其余步骤取中位数 |
| 算子运算量 | `run.log` → `[Pipeline] ops=` | 各 rank 在本次 pipeline 中统计到的运算量 |

缺少完整同步计时时，单步耗时可能为 `null`。比较八卡性能时，应同时记录并行策略、CPU offload、引擎版本和各 rank 的运算量。可用以下命令查看 NVIDIA Wan2.1 SP8 各次运行的算子统计。

```bash
grep -H -F '[Pipeline] ops=' logs/nvidia/infer/dist_8/wan21_1_3b_t2v_480p_81f_sp8/*/run.log
```

Hunyuan3D 的输出单独处理。沐曦和寒武纪保存并校验 `results/<平台>/infer/single/hunyuan3d/<run_id>/output.glb`。NVIDIA 使用独立的日志入口，保留 `run.log`，不生成 `run.json`，网格写入固定的 `results/nvidia/infer/single/hunyuan3d/demo.glb`，再次运行会覆盖该文件。
