# D14 五项 L24 评测

在 gapurgent 下指定导出的权重、新输出目录和设备。smoke 仅检查链路，quick 是正式评测。两种模式都冻结第 24 层输出，关闭 PLC。

```bash
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-smoke cpu smoke
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-quick 0 quick
```

## 首轮预算（D14 quick）

冻结 L24，关闭 PLC。每个编码器单独训练线性探针，Adam 学习率 0.001。配置见 configs/probes_l24.yaml。

| 探针 | 训练集 | 条数 | 约小时 | 更新步数 | 监测间隔（步） | 测试 |
|---|---|---:|---:|---:|---:|---|
| F0 + Mel | URGENT train_simulation 的 spk1.scp | 307,623 | 500.00 | 各 500,000 | 5,000 | URGENT non_blind 1,023 对 |
| PR | LibriSpeech train-clean-100 | 28,539 | 100.59 | 500,000 | 1,000 | test-clean 2,620 条 |
| SID | VoxCeleb1 split 1 全量 | 138,361 | 318.41 | 500,000 | 5,000 | split 3 共 8,251 条 |
| ER | IEMOCAP Session 2–5 | 4,446 | 5.56 | 50,000 | 1,000 | Session 1 共 1,085 条 |

首轮用于观察收敛，按优化器更新次数停止，实际累计音频时长只用于记录。声学任务按种子打乱 URGENT 清单，整句累加到 500 小时，两个头同步更新。每个编码器共 1,550,000 次更新。各任务在指定间隔和最后一步写入 test_curve.jsonl，批次明细逐批写入 batches.jsonl。quick 为正式入口，短测用 smoke。

训练时从原音频提取特征，在提取时在线调用 GAP URGENT 管线。种子 34，按 split、录音 ID 和 view=0 派生随机种子，SNR 在 −5 到 15 dB 内随机采样。每条只取一个退化版本，不预生成训练音频。后续更新复用特征，重跑同一配置时复现相同退化。五项统一读取 configs/d14_urgent_utterance.yaml。整句按 2 秒跨度分桶，桶内打乱，按未填充的音频总时长累加到最多 90 秒。下一条放不下就另开一批，单条超过 90 秒时独立成批，尾批保留。正式脚本忽略旧的 BATCH_SECONDS 和 BATCH_CONFIG 环境变量。

理解测试集每条录音从留出的混合来源随机生成一份，固定后跨模型复用，合计 11,956 条。F0 和 Mel 直接复用官方配对。五项均不另划验证集，test 仅监测，报告最后一步。若据此选择编码器，结果按开发评测解释。

在 ~/WORK/gsr/gapurgent 下运行，使用新输出目录。

```bash
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-l24-fixed 0 quick
```

# 冻结 WavLM / DeWavLM 的 F0 与 Mel 线性探针

训练和测试都把退化语音送进冻结、处于 eval 模式的编码器。干净参考用于生成退化和计算监督目标。默认读第 24 个 Transformer 层，不做混层，不使用训练时的辅助头。两个线性探针共享一次特征提取，各自保存最后一步。

## D14 直接运行

在 `gsr/gapurgent` 运行。使用 [D14 环境](../D14.md) 和本地权重。脚本不下载数据。每次用新的输出目录，参数依次是导出的权重、输出路径、单张 GPU 编号或 cpu、smoke 或 full。缺省为 CPU 短测。

```bash
# 各取训练和非盲测试清单的前 2 条，训练 1 轮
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
| 最终测试 | urgent2026_test/track1/nonblind_with_label | data/non_blind | 1023 |

使用 [URGENT 2026 Track 1](https://urgent-challenge.github.io/urgent2026/track1/) 的配对数据。按同一划分内的 ID 配对 wav.scp 与 spk1.scp。跨划分 ID 可以重复，代码检查规范化后的 clean 文件路径是否相同，不能发现另存的重复录音或说话人重叠。不要用无配对参考的 blind_noisy。脚本只读原音频。

## 复用缓存与自定义清单

```bash
source ../gap-env/bin/activate
base=../runs/probe-omni-l24

# 用已有 both 缓存重新单独训练 F0
python -m probes.acoustic train --train "$base/train" --monitor-test "$base/test" \
  --out "$base/f0-only" --task f0 --epochs 10 --seed 34
python -m probes.acoustic test --data "$base/test" --run "$base/f0-only" \
  --output "$base/f0-only/results.json"

# 从自己的 TSV 提取。为 train、test 分别指定清单和输出路径
python -m probes.acoustic extract --pairs pairs.tsv --encoder ../weights/WavLM-Large.pt \
  --out ../runs/my-probe/train --layer 24 --task both --device cpu
```

TSV 第一行为 `id`、`noisy`、`clean`、可选的 `condition`，使用制表符分隔。每行对应一个已经对齐的语音对，ID 在清单内唯一。相对路径默认以清单目录为基准，可用 `--root` 指定。也可把 `--pairs` 指向上述 SCP 目录并传入根目录。只接受音频路径，不执行管道命令。原始 SCP 没有条件列，结果统一归到 default。若要分退化类型报告，在 TSV 中提供 condition。

短测和手动提取默认遇到非法数据即停止。仅 full 启用 `--skip-invalid`，将无法解码、全静音、过短或长度不符的录音写到对应缓存的 skipped.jsonl。请核对跳过清单及各模型实际参评 ID。预先校正时延，代码无法判断等长音频是否存在相对延时。只有写完 index.json 的缓存才能用于训练和测试。切换编码器权重、层号或 PLC 需要重新提取。

## 目标和输出

- 输入和参考都转为单声道 16 kHz。按每条录音单独提取，避免跨样本补零。保留完整的 400 点感受野，步长 320 点。两个目标与特征共用帧中心。
- F0 探针输出 log2(F0 / 200 Hz) 和有声 logit。参考使用 pYIN，55–600 Hz，1024 点窗，左右各补 312 点对齐。缓存保留有声置信度。损失为参考有声帧的八度 L1 加所有帧清浊 BCE。f0_mae_cents 覆盖所有参考有声帧，包括被预测为无声的帧。无参考有声帧的测试组返回 null。vuv_error_pct 是清浊判错的帧百分比。
- Mel 探针预测 80 维自然对数 Mel 功率谱。400 点 Hann 窗、320 点帧移、Slaney 滤组、功率下限 1e-10。input_mel_mae 是直接比较退化音频与 clean 目标的基线。
- 每个任务都是单层线性映射，默认 Adam、学习率 0.001、按整句时长组批。保留句内帧序，按帧汇总指标。run/test_curve.jsonl 记录测试曲线，run/last_f0.pt 和 run/last_mel.pt 仅保存探针。results.json 包含整体及分条件指标、权重摘要、读出层、样本数和跳过数量。smoke 结果仅用于查错。
