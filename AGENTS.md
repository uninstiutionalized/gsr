# GSR 实验指南

在 D14 的 `~/WORK/gsr` 修改代码，分支为 `cgy_dev`。以下命令从 `gapurgent/` 执行。当前任务是评估冻结编码器的 L24 表征。

## 五项探针

1. 选定编码器权重。已有导出的 `.pt` 可直接使用。只有训练检查点时，按 [D14 训练与导出](gapurgent/D14.md#训练与导出) 导出。
2. 改动管线后用 `smoke` 检查五项任务能否跑通。短测分数不用于比较模型。
3. 正式实验用 `quick`。这是完整预算，按用户安排启动。将示例中的 GPU 0 换成已分配的卡，每次使用新输出目录。

```bash
weight=../weights/gap/DeWavLM-Omni.pt
bash probes/five_d14.sh "$weight" ../runs/omni-l24-smoke cpu smoke
```

正式训练（独立执行）

```bash
weight=../weights/gap/DeWavLM-Omni.pt
bash probes/five_d14.sh "$weight" ../runs/omni-l24-01 0 quick
```

## 读结果

在输出目录下查看 `acoustic/run/test_curve.jsonl` 和 `{pr,sid,er}/test_curve.jsonl`。四组各有 10 个测试集评测点，F0 和 Mel 共用一条训练循环。各组最终指标在 `{acoustic,pr,sid,er}/results.json`。当前用曲线判断收敛，报告最后一步，不按测试分数挑选权重。

## 维护约定

- [训练配置](gapurgent/configs/probes_l24.yaml) 管理采样、步数和评测间隔。[整句组批配置](gapurgent/configs/d14_urgent_utterance.yaml) 管理时长上限和分桶。修改协议时同步更新[探针说明](gapurgent/probes/README.md)。
- 训练从完整录音在线加噪，跨模型复用固定测试集。D14 已备好数据和环境，日常运行无需重建清单、测试音频或运行独立 SUPERB 实验。
- 主模型训练与探针评测分开。保留主训练的切段和验证设置。仅提交代码、配置和文档，数据、权重、缓存和运行结果留在 D14。
