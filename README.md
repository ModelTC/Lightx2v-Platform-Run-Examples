# LightX2V Platform Run Examples

本分支用于在 **NVIDIA CUDA、沐曦 MetaX C500、寒武纪 MLU590** 上运行 [LightX2V](https://github.com/ModelTC/LightX2V) 离线性能测试。每个平台提供 **14 个单卡用例和 10 个八卡用例**，共 72 个 Shell 入口和 72 份 JSON 配置。

所有用例配置 `infer_steps=10`，在加载 LightX2V 的 `base.sh` 后设置 `LIGHTX2V_PROFILE_OPS=1`。使用 dummy 权重测量推理耗时和算子运算量，生成内容不用于质量评估。单卡直接运行推理，八卡通过 `torchrun` 处理同一个样本，无需启动 HTTP 服务。

| 平台 | 单卡入口 | 八卡入口 | 推理配置 | Attention |
| --- | --- | --- | --- | --- |
| [NVIDIA CUDA](scripts/nvidia/README.md) | [single](scripts/nvidia/infer/single/) | [dist_8](scripts/nvidia/infer/dist_8/) | [configs/nvidia](configs/nvidia/) | `torch_sdpa` |
| [沐曦 MetaX C500](scripts/metax/README.md) | [single](scripts/metax/infer/single/) | [dist_8](scripts/metax/infer/dist_8/) | [configs/metax](configs/metax/) | `metax_flash_attn2` |
| [寒武纪 MLU590](scripts/mlu/README.md) | [single](scripts/mlu/infer/single/) | [dist_8](scripts/mlu/infer/dist_8/) | [configs/mlu](configs/mlu/) | `mlu_flash_attn` |

首次运行可从 [Wan2.1 单卡示例](#首次运行) 开始。完整用例见 [单样本单卡推理](#单样本单卡推理) 和 [单样本八卡推理](#单样本八卡推理)。运行后可查看 [日志与性能指标](#日志与性能指标)。

NVIDIA 用例已有 H100 运行记录。沐曦和寒武纪目前只完成脚本和配置的静态检查，尚未在对应硬件上验证。

## 目录结构

```text
.
├── configs/
│   ├── nvidia/                         # single/ 和 dist_8/
│   ├── metax/                          # single/ 和 dist_8/
│   └── mlu/                            # single/ 和 dist_8/
├── scripts/
│   ├── download_dummy_model.py         # 下载模型资源，在本地构造 dummy 权重
│   ├── nvidia/
│   │   ├── prepare_single_dummy_models.sh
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
│   ├── run_record.py                   # 生成 run.json 并解析性能指标
│   └── tests/test_download_dummy_model.py
├── logs/                               # 运行日志和套件汇总，不提交到 Git
└── results/                            # Hunyuan3D 网格等运行产物，不提交到 Git
```

仓库还保留 [昇腾推理脚本](scripts/ascend/infer/) 和 [昇腾配置](configs/ascend_npu/)。原有全量权重及服务测试见 [旧版 README](https://github.com/ModelTC/Lightx2v-Platform-Run-Examples/blob/3374976a6cf9b90fe13729f9f3a1c0fc47d5bd81/README.md)。沐曦和寒武纪的部分旧服务入口仍引用已移除的离线用例。

## 使用前准备

各入口在脚本开头写明固定路径。更换部署目录时，同步修改脚本路径、批量工具中的项目根目录和 JSON 中的 `dit_original_ckpt`。

| 资源 | NVIDIA | 沐曦、寒武纪 |
| --- | --- | --- |
| Examples 项目 | `/data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples` | `/data/Lightx2v-Platform-Run-Examples` |
| LightX2V 主项目 | `/data/nvme1/wangshankun/x2v_platform_profile/LightX2V` | `/data/LightX2V` |
| dummy 模型根目录 | `/data/nvme1/dummy_models` | `/data/dummy_models` |
| LTX-2.3 输入音频 | `/data/nvme1/wangshankun/x2v_platform_profile/LightX2V/assets/inputs/audio/seko_input.mp3` | `/data/LightX2V/assets/inputs/audio/seko_input.mp3` |
| Hunyuan3D 输入图 | `/data/nvme0/wangyingrui/Hunyuan3D-2.1/assets/demo.png` | `/data/dummy_models/Hunyuan3D-2.1/assets/demo.png` |

1. 在对应硬件环境中安装 LightX2V 及平台依赖，确认能导入 `lightx2v`。八卡用例还需要 `torchrun` 和可用的多卡通信环境。
2. 下载器依赖 `huggingface_hub`、`requests` 和 `filelock`。构造 PyTorch ZIP 权重需要 PyTorch，从本地组件配置构造权重还需要对应的 `diffusers` 或 `transformers` 模型实现。
3. NVIDIA 和沐曦通过 `CUDA_VISIBLE_DEVICES` 选择设备，寒武纪使用 `MLU_VISIBLE_DEVICES`。单卡默认使用 0 号卡，NVIDIA 的 Hunyuan3D 默认使用 7 号卡。八卡默认使用 0–7。

### 首次运行

在 NVIDIA 机器上准备 Wan2.1 1.3B 并运行 480p、81 帧的单卡用例。首次准备模型需要联网，后续运行直接读取本地文件。

```bash
cd /data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples

python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B \
    --metadata-only diffusion_pytorch_model.safetensors

bash scripts/nvidia/infer/single/run_wan21_1_3b_t2v_480p_81f.sh
```

沐曦和寒武纪机器使用相同的模型目录结构。在目标机器上执行准备命令。

```bash
cd /data/Lightx2v-Platform-Run-Examples

python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/dummy_models/Wan2.1-T2V-1.3B \
    --metadata-only diffusion_pytorch_model.safetensors
```

准备完成后，按平台选择一条命令。

- 沐曦 C500 运行 `bash scripts/metax/infer/single/run_wan21_1_3b_t2v_480p_81f.sh`。
- 寒武纪 MLU590 运行 `bash scripts/mlu/infer/single/run_wan21_1_3b_t2v_480p_81f.sh`。

## 下载模型与本地构造 dummy 权重

[下载器](scripts/download_dummy_model.py) 保留上游仓库的目录树和文件名，下载配置、分词器、分片索引等非权重文件。默认通过 HTTP Range 读取权重文件头或 ZIP 目录中的结构信息，在本地生成稀疏的零值权重。远端未正确响应范围请求时，下载器会报错退出，避免下载完整权重。

### 批量准备

[批量准备脚本](scripts/nvidia/prepare_single_dummy_models.sh) 覆盖单卡和八卡用例所需的模型及辅助组件。脚本固定使用 NVIDIA 的目录。沐曦、寒武纪可按脚本中的模型清单和参数准备相同文件，输出到 `/data/dummy_models`。

```bash
cd /data/nvme1/wangshankun/x2v_platform_profile/Lightx2v-Platform-Run-Examples
bash scripts/nvidia/prepare_single_dummy_models.sh
```

| 模型 | 准备说明 |
| --- | --- |
| Wan2.1 1.3B、Self-Forcing | 共用 `Wan2.1-T2V-1.3B`。DiT 文件只保存 `_tensor_meta`，配置启用 `dummy_model=true`，由 LightX2V 按形状和类型创建张量 |
| MiniMax H3 | 使用 `MiniMaxAI/MiniMax-H3` 的文本生成组件。未使用的 `FL2VA/`、`Ref2VA/` 和 `transformer_ref/` 权重保留为空文件 |
| HunyuanVideo 1.5 | 额外准备 Qwen2.5-VL、ByT5 和 Glyph-SDXL-v2。批量脚本从 ModelScope 获取 Glyph-SDXL-v2 |
| LTX-2.3 | `model_path` 指向 `LTX-2`，DiT 文件位于 `LTX-2.3/ltx-2.3-22b-dev.safetensors`。两个目录都要保留 |
| Hunyuan3D 2.1 | 使用 `--hunyuan3d-surface` 构造可导出网格的形状权重，另备 500×500 RGBA 输入图。几何解码与导出需要 `scikit-image` 和 `trimesh` |
| FLUX.2-dev | 从 Hugging Face 准备时需要仓库访问权限。已有本地组件配置和索引时可离线构造 |
| Qwen-Image-2512、LongCat-Image、Z-Image-Turbo | 使用下载器默认的稀疏权重模式 |

### 分步准备与离线构造

需要先检查目录树时，第一条命令下载非权重资源并创建零字节占位文件。第二条命令仍需联网读取权重元数据，将空文件补齐到可加载状态。

```bash
python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B --prepare-only
python scripts/download_dummy_model.py Wan-AI/Wan2.1-T2V-1.3B /data/nvme1/dummy_models/Wan2.1-T2V-1.3B --metadata-only diffusion_pytorch_model.safetensors
```

已有组件的 `config.json` 和相应分片索引时，可用 `--from-config` 直接在本地构造 safetensors。以 FLUX.2-dev 为例，分别处理三个组件。

```bash
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/transformer /data/nvme1/dummy_models/FLUX.2-dev/transformer
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/text_encoder /data/nvme1/dummy_models/FLUX.2-dev/text_encoder
python scripts/download_dummy_model.py --from-config /data/nvme1/dummy_models/FLUX.2-dev/vae /data/nvme1/dummy_models/FLUX.2-dev/vae
```

下载器会跳过已有的非空权重。更换版本或权重构造方式时，建议使用新目录。稀疏文件的逻辑大小可能接近完整权重，实际磁盘占用可用 `du -sh` 查看。跨机器复制时需保留稀疏文件结构，例如使用 `rsync -aS`。

可在项目根目录运行 `python -m unittest -v scripts.tests.test_download_dummy_model`，离线检查占位文件、元数据、稀疏权重和 HTTP Range 处理。

## 单样本单卡推理

三平台的脚本名一致。入口位于 `scripts/<平台>/infer/single/`，对应配置位于 `configs/<平台>/single/`。通常 `run_<case_id>.sh` 对应 `<case_id>.json`，Hunyuan3D 使用 `hunyuan3d_shape.json`。表内尺寸按宽×高排列，CPU offload 以各平台 JSON 配置为准。

| 用例 | 目标规格 | 步数 | CPU offload | 入口脚本 |
| --- | --- | ---: | --- | --- |
| Wan2.1 T2V 1.3B | 832×480，81 帧 | 10 | 无 | `run_wan21_1_3b_t2v_480p_81f.sh` |
| Wan2.1 T2V 1.3B | 1280×720，81 帧 | 10 | 无 | `run_wan21_1_3b_t2v_720p_81f.sh` |
| Wan2.1 Self-Forcing 1.3B | 832×480，81 帧 | 10 | 无 | `run_wan21_1_3b_self_forcing_t2v_480p_81f.sh` |
| Wan2.1 Self-Forcing 1.3B | 1280×720，81 帧 | 10 | 无 | `run_wan21_1_3b_self_forcing_t2v_720p_81f.sh` |
| MiniMax H3 480p | 832×480，362 帧 | 10 | DiT block、文本编码器、VAE | `run_minimax_h3_t2v_480p_15s.sh` |
| MiniMax H3 720p | 1280×704，362 帧 | 10 | DiT block、文本编码器、VAE | `run_minimax_h3_t2v_720p_15s.sh` |
| HunyuanVideo 1.5 T2V | 848×480，121 帧 | 10 | NVIDIA、沐曦卸载 Qwen2.5-VL | `run_hunyuan_video_15_t2v_480p_121f.sh` |
| HunyuanVideo 1.5 T2V | 1264×720，121 帧 | 10 | NVIDIA、沐曦卸载 Qwen2.5-VL | `run_hunyuan_video_15_t2v_720p_121f.sh` |
| LTX-2.3 S2V 22B dev | 768×512，81 帧 | 10 | DiT model、Gemma | `run_ltx2_3_22b_dev_s2v_768x512_81f.sh` |
| FLUX.2-dev T2I | 1344×768 | 10 | NVIDIA、沐曦用 block，寒武纪用 model 并卸载 Mistral3 | `run_flux2_dev_t2i_1344x768.sh` |
| Qwen-Image-2512 T2I | 1664×928 | 10 | 仅沐曦卸载 DiT 和 Qwen2.5-VL | `run_qwen_image_2512_t2i_1664x928.sh` |
| LongCat-Image T2I | 1344×768 | 10 | 无 | `run_longcat_image_t2i_1344x768.sh` |
| Z-Image-Turbo T2I | 1664×928 | 10 | 无 | `run_z_image_turbo_t2i_1664x928.sh` |
| Hunyuan3D 2.1 I23D | 500×500 输入图，输出 GLB | 10 | 无 | `run_hunyuan3d.sh` |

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
| LongCat-Image T2I | CFG2×SP4 | 1344×768 | `run_longcat_image_t2i_1344x768_cfg2_sp4.sh` |

FLUX.2-dev 的 SP8 使用 `unload_modules` 分阶段加载和释放组件，TP8 则卸载 Mistral3 和 VAE。MiniMax H3 的 SP8 和 TP8 均启用 DiT block、文本编码器和 VAE 的 CPU offload。其余八卡用例关闭 CPU offload。

**Wan2.1 1.3B 八卡需要配套的 LightX2V 引擎。** 模型有 12 个注意力头，无法均分到 8 张卡。以下逻辑由独立的 LightX2V 仓库实现，部署时需要确认引擎支持这两个配置项。

- SP8 使用 `parallel.wan_pad_attention_heads`。通信前将头数从 12 补到 16，注意力计算完成后裁回 12 个头。算子统计包含补齐开销。
- TP8 使用 `parallel.wan_uneven_attention_heads` 和 `dummy_model=true`。前四张卡各处理 2 个头，后四张卡各处理 1 个头。权重按完整的头分片，RMSNorm 仍按全局 1536 维计算。各卡负载不同。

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

普通用例由 [公共运行脚本](scripts/lib/infer_runtime.sh) 归档。图像和视频用例默认不保存最终 PNG 或 MP4。下面的 `<平台>` 为 `nvidia`、`metax` 或 `mlu`，`<运行目录>` 为 `single` 或 `dist_8`。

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
