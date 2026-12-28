# D14 五项 L24 快速评测

在 gapurgent 下指定导出的权重、新输出目录和设备。smoke 仅检查链路，quick 是小预算评测。两种模式都冻结第 24 层输出，关闭 PLC。

```bash
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-smoke cpu smoke
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-quick 0 quick
```

## 多失真和样本预算

五项任务共用 loaders/dataloader.py 中的 URGENT3Dataset.simulate。背景和房间响应按 train、validation、test_assets 分开。训练每条语音生成两次退化，验证和理解测试各一次。种子由 GAP_SEED、划分、录音和视图编号派生，与编码器、worker 数无关。默认 SNR 在 −5 至 15 dB 间按整数含端点采样。D14 的 GAP 配置按 25%、40%、20%、15% 抽取 0、1、2、3 种额外失真，包括带宽限制、削波、编解码、丢包。混响另抽，未启用风噪。可改范围，例如：

```bash
SNR_MIN=-10 SNR_MAX=20 GAP_SEED=34 bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-wide 0 quick
```

首轮用 DeWavLM 一轮 4 万段 × 4 秒（44.4 小时）作量级参考。以下为当前 D14 清单估算，短测和小预算指标不与标准 SUPERB 比较。

|任务|原始训练录音|独立退化|缓存遍历|线性头更新|
|---|---:|---:|---:|---:|
|F0 和 Mel 共享|12262|24524|1|约 3575|
|PR|2810|5620|2|1406|
|SID|12510|25020|1|782|
|ER|3423|6846|2|856|

* F0 和 Mel 在 URGENT 训练参考中抽约 20 小时，验证用 validation 参考。用 GAP 同步产生的目标计算标签，混响时目标含早期反射。最终测试直接读官方 non_blind 配对，不再加噪。每批 2048 帧，分片尾批保留。跳过无效录音后以 acoustic/run/run.json 为准。
* PR 在 train-clean-100 抽约 10 小时，保留完整语句，用 S3PRL 词典和线性 CTC，贪心解码。SID 沿用 VoxCeleb1 划分，每人最多 10 条训练录音，用 GAP 取 4 秒片段。ER 为 IEMOCAP 四分类，Session 1 测试，Session 2 验证，其余训练。SID 和 ER 用时间均值池化加线性层。每批分别为 8、32、16 条。缓存第二次遍历不产生新失真。各任务 results.json 记录步数与累计样本量，JSONL 记录退化参数。
* 单独运行理解任务前激活 gap-env，按 five_d14.sh 设置 FFmpeg 动态库路径，运行 python -m probes.understanding WEIGHT NEW_DIR --device cuda:0 --tasks pr sid er --snr -5 15。原 superb/run.sh 保留无额外加噪的独立入口。

# 冻结 WavLM / DeWavLM 的 F0 与 Mel 线性探针

三个划分都把退化语音送进冻结、处于 eval 模式的编码器。干净参考用于生成退化和计算监督目标。默认读第 24 个 Transformer 层，不做混层，不使用训练时的辅助头。两个线性探针共享一次特征提取，各自按验证集指标选模。

## D14 直接运行

在 `gsr/gapurgent` 运行。使用 [D14 环境](../D14.md) 和本地权重。脚本不下载数据。每次用新的输出目录，参数依次是导出的权重、输出路径、单张 GPU 编号或 cpu、smoke 或 full。缺省为 CPU 短测。

```bash
# 各取训练、验证和非盲测试清单的前 2 条，训练 1 轮
bash probes/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/probe-smoke cpu smoke

# 全量对比。将 0 替换成实际分配的卡号
bash probes/run_d14.sh ../weights/WavLM-Large.pt ../runs/probe-wavlm-l24 0 full
bash probes/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/probe-omni-l24 0 full

# 单项和其他层。TASK 支持 both、f0、mel
LAYER=12 TASK=mel bash probes/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/probe-omni-l12-mel 0 full
```

自己的蒸馏模型先用 [export_dewavlm.py](../export_dewavlm.py) 导出包含 cfg、model 的 .pt。只加载可信权重。默认关闭丢包掩码以统一比较，`PLC=1` 启用已有的 GAP 丢包检测。对照组应保持 PLC、数据及层选择一致。全量默认 `WORKERS=4`、`EPOCHS=10`。pYIN 在 CPU 上计算。全量每个编码器每层约需 **580 GB** 磁盘，按约 709 小时训练音频、两次退化、每秒 50 帧、1024 维 FP16 特征和 FP32 目标估算。请先短测并核对配额。只换探针可直接重用已生成的缓存。

### 配对清单

默认 `DATASETS=/hpc_stor03/sjtu_home/yiwei.guo/datasets`。允许分别覆盖 `URGENT_TRAIN` 和 `URGENT_TEST`。下表计数来自 D14 的 SCP 行数。

| 用途 | 相对 DATASETS 的根目录 | 根目录下的清单目录 | 条数 |
| --- | --- | --- | ---: |
| 训练 | urgent26_track1_universal_se/urgent26_track2_se_dataset | data/train_simulation | 436240 |
| 验证选模 | 同训练 | data/validation | 2200 |
| 最终测试 | urgent2026_test/track1/nonblind_with_label | data/non_blind | 1023 |

使用 [URGENT 2026 Track 1](https://urgent-challenge.github.io/urgent2026/track1/) 的配对数据。按同一划分内的 ID 配对 wav.scp 与 spk1.scp。跨划分 ID 可以重复，代码检查规范化后的 clean 文件路径是否相同，不能发现另存的重复录音或说话人重叠。不要用无配对参考的 blind_noisy。脚本只读原音频。

## 复用缓存与自定义清单

```bash
source ../gap-env/bin/activate
base=../runs/probe-omni-l24

# 用已有 both 缓存重新单独训练 F0
python -m probes.acoustic train --train "$base/train" --dev "$base/dev" \
  --out "$base/f0-only" --task f0 --epochs 10 --seed 34
python -m probes.acoustic test --data "$base/test" --run "$base/f0-only" \
  --output "$base/f0-only/results.json"

# 从自己的 TSV 提取。为 train、dev、test 分别指定清单和输出路径
python -m probes.acoustic extract --pairs pairs.tsv --encoder ../weights/WavLM-Large.pt \
  --out ../runs/my-probe/train --layer 24 --task both --device cpu
```

TSV 第一行为 `id`、`noisy`、`clean`、可选的 `condition`，使用制表符分隔。每行对应一个已经对齐的语音对，ID 在清单内唯一。相对路径默认以清单目录为基准，可用 `--root` 指定。也可把 `--pairs` 指向上述 SCP 目录并传入根目录。只接受音频路径，不执行管道命令。原始 SCP 没有条件列，结果统一归到 default。若要分退化类型报告，在 TSV 中提供 condition。

短测和手动提取默认遇到非法数据即停止。full 启用 `--skip-invalid`，将无法解码、全静音、过短或长度不符的录音写到对应缓存的 skipped.jsonl。请核对跳过清单及各模型实际参评 ID。预先校正时延，代码无法判断等长音频是否存在相对延时。只有写完 index.json 的缓存才能用于训练和测试。切换编码器权重、层号或 PLC 需要重新提取。

## 目标和输出

- 输入和参考都转为单声道 16 kHz。按每条录音单独提取，避免跨样本补零。保留完整的 400 点感受野，步长 320 点。两个目标与特征共用帧中心。
- F0 探针输出 log2(F0 / 200 Hz) 和有声 logit。参考使用 pYIN，55–600 Hz，1024 点窗，左右各补 312 点对齐。缓存保留有声置信度。损失为参考有声帧的八度 L1 加所有帧清浊 BCE。按验证 f0_loss 最小选模。f0_mae_cents 覆盖所有参考有声帧，包括被预测为无声的帧。无参考有声帧的测试组返回 null。vuv_error_pct 是清浊判错的帧百分比。
- Mel 探针预测 80 维自然对数 Mel 功率谱。400 点 Hann 窗、320 点帧移、Slaney 滤组、功率下限 1e-10。按验证 mel_mae 最小选模。input_mel_mae 是直接比较退化音频与 clean 目标的基线。
- 每个任务都是单层线性映射，默认 Adam、学习率 0.001、每批 2048 帧。按分片和片内帧打乱，按帧汇总指标。run/dev.jsonl 记录验证曲线，run/best.json 标明各自选中的 epoch，run/best_f0.pt 和 run/best_mel.pt 仅保存探针。results.json 包含整体及分条件指标、权重摘要、读出层、样本数和跳过数量。smoke 结果仅用于查错。
