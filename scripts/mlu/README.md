# Cambricon MLU590 离线推理

MLU 提供 14 个单卡和 10 个八卡用例。单卡和八卡使用 `/data/LightX2V`、`/data/dummy_models` 和 `mlu_flash_attn`，运行 10 步并设置 `LIGHTX2V_PROFILE_OPS=1`。模型准备、用例规格及 Wan 2.1 八卡引擎依赖见 [NVIDIA 性能用例](../nvidia/README.md)。准备模型时将输出根目录改为 `/data/dummy_models`。

- 正式入口默认使用 `PROFILING_DEBUG_LEVEL=2`。
- `run.log` 保存 Level1 单步和 Level2 全流程 profile。
- `run.json` 的 `metrics.dit_step_profile.steps` 保存逐步、逐 rank
  `infer_main` 数据；多卡作业级时间取每步最慢 rank，不跨 rank 求和。
- 只有同步、rank 完整且步数完整的数据才进入 DiT/step 和首步汇总。
- 每个脚本只测试一个样本，报告端到端耗时和逐步 DiT 耗时。

完整套件：

```bash
bash scripts/mlu/run_all_detached.sh
```

套件按所选用例生成本次运行的汇总。

```text
logs/mlu/infer/suites/<suite_id>/second_run_results.md
logs/mlu/infer/suites/<suite_id>/second_run_results.json
```

历史产物报告可手工重新聚合。

```bash
python scripts/aggregate_infer_reports.py --platform mlu
```

如需进行不计入正式报告的探索性无 profile 运行，可以显式设置
`INFER_PROFILE_LEVEL=0`。
