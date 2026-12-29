# D14 五项语音表征评测

在 gapurgent 下指定导出的权重、新输出目录和设备。smoke 仅检查链路，quick 是正式评测。两种模式都冻结编码器，关闭 PLC，默认读取 L24。

```bash
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-smoke cpu smoke
bash probes/five_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/omni-quick 0 quick
```

## 选择探针输入

统一入口读取 [配置中的 layer](../configs/probes_l24.yaml)。环境变量 `LAYER` 可覆盖配置。单独运行 `probes.acoustic extract` 或 `probes.understanding` 时，命令行 `--layer` 优先级最高。每次运行使用新的输出目录。

```bash
weight=../weights/gap/DeWavLM-Omni.pt
LAYER=12 bash probes/five_d14.sh "$weight" ../runs/omni-l12 cpu smoke
LAYER=weighted bash probes/five_d14.sh "$weight" ../runs/omni-weighted cpu smoke
```

- 整数 0 表示第一个 Transformer 块的输入，1 到 N 表示对应块输出。N 由检查点决定，WavLM-Large 为 24。
- `weighted` 采用 [S3PRL Featurizer](https://github.com/s3prl/s3prl/blob/ec8064b5889f81ca460fbe2c094ce576a6f120b7/s3prl/upstream/interfaces.py#L217-L248) 的标量加权方式。每项任务独立学习 N+1 个标量，全部从 0 开始，经 softmax 后沿层维求加权和。初始各层等权。F0 与 Mel 共用编码器输出，各自学习层权重和线性头。SID、ER 先逐层做时间平均，与先混合再平均等价。PR、F0、Mel 保留逐帧特征。
- 两种模式都读取 GSR WavLM 的原始 `layer_reps`，不额外做逐帧或整句归一化。编码器内部计算与主训练保持原样。旧版单层缓存做过整句归一化，进行新对比时需要重新提取。训练缓存和测试缓存的模式、层号及归一化必须一致。
- 加权模式的 `results.json` 中，`layer_weights` 按任务列出 L0 到 LN 的最终权重。探针检查点保留原始 logits。各层的数值尺度可能不同，不能仅凭权重判断重要性。

### 训练特征的提取方式

五项入口按取层配置自动选择。无需再设置缓存开关。

| LAYER | 五项探针如何训练 | 训练时保存的内容 |
|---|---|---|
| 单层，默认 24 | 先逐句提取一次，再重复读取 | 冻结的单层 FP16 特征和标签 |
| weighted 或 all | 每次更新按时长组批，在线生成固定退化并提取原始各层 | F0、Mel 的标签和录音索引，理解任务的清单与监督标签 |

加权训练时编码器保持 eval 并关闭梯度。在支持 BF16 的 CUDA 设备上启用 BF16 自动混合精度，其他设备用 FP32。编码器输出转为 FP32 后进入各探针。时间维补齐部分不参与注意力、池化或损失。长度差异过大的录音分组前向，仍然只做一次优化器更新。F0 与 Mel 共享同一次前向，分别学习层权重。正式运行默认用 4 个进程处理音频，短测默认 0，可通过 WORKERS 覆盖。

两种模式的固定测试特征均提取一次，供全部验证点复用。PR 的加权测试特征约占 50 GB 临时空间，任务结束即释放。500 小时加权训练保留约 30 GB 的 F0、Mel 标签，按需映射读取。训练期间需保留原始音频、噪声和混响素材。各任务的 results.json 记录 train_extraction 和 train_encoder_dtype。

## 首轮预算（D14 quick）

每个编码器单独训练探针，Adam 学习率 0.001。配置见 configs/probes_l24.yaml。

| 探针 | 训练集 | 条数 | 约小时 | 更新步数 | 测试 |
|---|---|---:|---:|---:|---|
| F0 + Mel | GSR clean500 | 348,768 | 500.00 | 各 500,000 | URGENT non_blind 1,023 对 |
| PR | LibriSpeech train-clean-100 | 28,539 | 100.59 | 500,000 | test-clean 2,620 条 |
| SID | VoxCeleb1 split 1 全量 | 138,361 | 318.41 | 500,000 | split 3 共 8,251 条 |
| ER | IEMOCAP Session 2–5 | 4,446 | 5.56 | 50,000 | Session 1 共 1,085 条 |

按优化器更新次数停止。F0 和 Mel 同步更新，每个编码器共 1,550,000 次更新。每完成 10% 的更新就在固定测试集上验证。最终报告使用最后一步权重，不用测试分数选模型或早停。ER 固定留出 Session 1。查看输出目录下 acoustic、pr、sid、er 各自的 results.json。

训练时从原音频提取特征，在提取时在线调用 GAP URGENT 管线。种子 34，按 split、录音 ID 和 view=0 派生随机种子，SNR 在 −5 到 15 dB 内随机采样。每条只取一个退化版本，不预生成训练音频。单层复用缓存，加权模式每次按同一录音 ID 和种子重建退化。五项统一读取 configs/d14_urgent_utterance.yaml。整句按 2 秒跨度分桶，桶内打乱，按未填充的音频总时长累加到最多 90 秒。下一条放不下就另开一批，单条超过 90 秒时独立成批，尾批保留。正式脚本忽略旧的 BATCH_SECONDS 和 BATCH_CONFIG 环境变量。

理解测试集每条录音从留出的混合来源随机生成一份，固定后跨模型复用，合计 11,956 条。F0 和 Mel 直接复用官方配对。五项均不另划验证集。

## 训练曲线和验证

在 gapurgent 下把日志目录指向一次五项实验的根目录即可查看全部任务。

```bash
../gap-env/bin/python -m tensorboard.main --logdir ../runs/omni-quick --port 6006
```

- 每个优化器更新记录 `train/loss`。声学实验同时记录 `train/f0_loss` 和 `train/mel_loss`，总损失为两者之和。PR 记录 CTC 损失，SID 和 ER 记录交叉熵。
- 固定步数的验证点由 `training.py` 统一计算。F0、Mel、PR、SID 每 50,000 步一次，ER 每 5,000 步一次。各组共 10 次，末步不重复。步数不能整除时向上取整并去重，2 步短测每步验证。独立按 epoch 运行的声学实验保留每轮末尾验证。
- 每次验证记录 `test/loss` 和对应指标，包括音高误差、清浊错误率、Mel MAE、PER、准确率和 UAR。各任务复用固定测试特征。测试集参与了监测，后续若据此选超参数，应将这些分数视作开发评测。
- 训练目录为 `acoustic/run`、`pr`、`sid`、`er`。每个目录下的 `tensorboard/` 保存事件，`test_curve.jsonl` 保存验证点，`batches.jsonl` 保存训练批次。

`records.py` 维护理解任务划分，`cache.py` 管理标签与特征缓存，`online.py` 负责在线组批和固定退化，`features.py` 定义取层和预测头，`training.py` 统一管理更新、计数和日志。任务损失及指标分别在 `acoustic.py` 和 `understanding.py`。

## 在其他服务器匹配 500 小时 clean 语音

[clean500.txt](../splits/clean500.txt) 每行一个原始文件名，含扩展名，无表头。使用 ModelScope 的 speech 下 dns_read_speech、libritts、vctk、nnces、seniortalk 五个目录，解包时保留目录层次。按文件名匹配，不依赖 D14 路径或 URGENT 的 fileid 编号。不要先扁平化覆盖重名文件。

在 gapurgent 目录执行以下命令。匹配工具只依赖 Python 标准库，按原顺序输出绝对路径，缺失、重名或扩展名不符时停止。输出文件须为新文件。

```bash
export PROBE_CLEAN_ROOT=/path/to/extracted/speech
python splits/clean500.py --root "$PROBE_CLEAN_ROOT" --output clean500.paths
```

五项入口读取该环境变量。未设置时用 D14 的 ../data/train.tsv。训练仍需原有噪声、RIR、测试集与权重。原 500 小时缓存不能混用。生成清单时在全量训练素材中按忽略大小写的文件主名排重，过滤短于 0.5 秒的录音，按种子 34 打乱，累加源清单时长至 500 小时。独立 full 模式仍使用 URGENT 的原训练配对。

# 冻结 WavLM / DeWavLM 的 F0 与 Mel 线性探针

训练和测试都把退化语音送进冻结、处于 eval 模式的编码器。干净参考用于生成退化和计算监督目标。取层方式和五项入口相同，不使用蒸馏阶段的辅助头。两个线性探针共享一次特征提取，各自保存最后一步。

## D14 直接运行

在 `gsr/gapurgent` 运行。使用 [D14 环境](../D14.md) 和本地权重。脚本不下载数据。每次用新的输出目录，参数依次是导出的权重、输出路径、单张 GPU 编号或 cpu、smoke、quick 或 full。缺省为 CPU 短测。

```bash
# 训练和非盲测试各取 2 条，短测 2 步
bash probes/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/probe-smoke cpu smoke

# 独立声学实验使用 full 按轮训练。五项正式评测使用文首 quick 命令
bash probes/run_d14.sh ../weights/WavLM-Large.pt ../runs/probe-wavlm-l24 0 full
bash probes/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/probe-omni-l24 0 full

# 单项和其他层。TASK 支持 both、f0、mel
LAYER=12 TASK=mel bash probes/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/probe-omni-l12-mel 0 full
```

自己的蒸馏模型先用 [export_dewavlm.py](../export_dewavlm.py) 导出包含 cfg、model 的 .pt。只加载可信权重。默认关闭丢包掩码以统一比较，单层独立实验可用 `PLC=1` 启用已有的 GAP 丢包检测，加权在线训练关闭 PLC。对照组应保持 PLC、数据及层选择一致。全量默认 `WORKERS=4`、`EPOCHS=10`。pYIN 在 CPU 上计算。只换探针可直接重用已生成的缓存。

### 配对清单

默认 `DATASETS=/hpc_stor03/sjtu_home/yiwei.guo/datasets`。允许分别覆盖 `URGENT_TRAIN` 和 `URGENT_TEST`。下表计数来自 D14 的 SCP 行数。

| 用途 | 相对 DATASETS 的根目录 | 根目录下的清单目录 | 条数 |
| --- | --- | --- | ---: |
| 训练 | urgent26_track1_universal_se/urgent26_track2_se_dataset | data/train_simulation | 436240 |
| 最终测试 | urgent2026_test/track1/nonblind_with_label | data/non_blind | 1023 |

使用 [URGENT 2026 Track 1](https://urgent-challenge.github.io/urgent2026/track1/) 的配对数据。按同一划分内的 ID 配对 wav.scp 与 spk1.scp。跨划分 ID 可以重复，代码检查规范化后的 clean 文件路径是否相同，不能发现另存的重复录音或说话人重叠。不要用无配对参考的 blind_noisy。脚本只读原音频。

## 复用缓存与自定义清单

独立 extract 处理已配对的 TSV 时仍可显式导出特征。使用五项入口或指定 --gap-split train 时，加权模式的训练目录只保存标签和索引，train 自动加载原编码器。

```bash
source ../gap-env/bin/activate
base=../runs/probe-omni-l24

# 用已有 both 缓存重新单独训练 F0
python -m probes.acoustic train --train "$base/train" --monitor-test "$base/test" \
  --out "$base/f0-only" --task f0 --epochs 10 --seed 34
# 从自己的 TSV 提取。为 train、test 分别指定清单和输出路径
python -m probes.acoustic extract --pairs pairs.tsv --encoder ../weights/WavLM-Large.pt \
  --out ../runs/my-probe/train --layer 24 --task both --device cpu
```

TSV 第一行为 `id`、`noisy`、`clean`、可选的 `condition`，使用制表符分隔。每行对应一个已经对齐的语音对，ID 在清单内唯一。相对路径默认以清单目录为基准，可用 `--root` 指定。也可把 `--pairs` 指向上述 SCP 目录并传入根目录。只接受音频路径，不执行管道命令。原始 SCP 没有条件列，结果统一归到 default。若要分退化类型报告，在 TSV 中提供 condition。

短测和手动提取默认遇到非法数据即停止。仅 full 启用 `--skip-invalid`，将无法解码、全静音、过短或长度不符的录音写到对应缓存的 skipped.jsonl。请核对跳过清单及各模型实际参评 ID。预先校正时延，代码无法判断等长音频是否存在相对延时。只有写完 index.json 的缓存才能用于训练和测试。切换编码器权重、层号或 PLC 需要重新提取。

## 目标和输出

- 输入和参考都转为单声道 16 kHz。离线逐句提取，在线按长度掩码去除补齐帧。保留完整的 400 点感受野，步长 320 点。两个目标与特征共用帧中心。
- F0 探针输出 log2(F0 / 200 Hz) 和有声 logit。参考使用 pYIN，55–600 Hz，1024 点窗，左右各补 312 点对齐。缓存保留有声置信度。损失为参考有声帧的八度 L1 加所有帧清浊 BCE。f0_mae_cents 覆盖所有参考有声帧，包括被预测为无声的帧。无参考有声帧的测试组返回 null。vuv_error_pct 是清浊判错的帧百分比。
- Mel 探针预测 80 维自然对数 Mel 功率谱。400 点 Hann 窗、320 点帧移、Slaney 滤组、功率下限 1e-10。input_mel_mae 是直接比较退化音频与 clean 目标的基线。
- 每个任务都是单层线性映射，默认 Adam、学习率 0.001、按整句时长组批。保留句内帧序，按帧汇总指标。run/last_f0.pt 和 run/last_mel.pt 仅保存探针。results.json 包含整体及分条件指标、权重摘要、读出层、样本数和跳过数量。smoke 结果仅用于查错。
