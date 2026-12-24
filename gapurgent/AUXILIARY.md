# DeWavLM 的 clean 目标与消融实验

学生只输入退化语音，预测头读取学生第 24 层的连续表征 z。冻结的教师只输入对应的干净片段。所有样本为 16 kHz 单声道等长片段，训练用 4 秒，短测用 1 秒。推理与 SUPERB 仅需导出的学生。

主损失始终是 z 与 clean WavLM L24 的 MSE，权重 1。总损失加上各辅助项与其权重的乘积。没有指定辅助配置时保持原目标。ASR、ER 使用可选的片段级标注，其余分支不需要这些标签。

| 配置文件（configs/aux/） | 辅助监督 | 主要用途 |
| --- | --- | --- |
| [holitok.yaml](configs/aux/holitok.yaml) | ASR + ER + WeSpeaker + 对抗波形重建 | 主实验 |
| [holitok_wave.yaml](configs/aux/holitok_wave.yaml) | 仅增加对抗波形重建 | 生成分支对照 |
| [holitok_multi.yaml](configs/aux/holitok_multi.yaml) | Whisper + WeSpeaker + 对抗波形重建 | 多教师对照 |
| asr.yaml | Whisper large-v3 编码器末层，逐帧 1−cos | PR 对照 |
| speaker.yaml | WeSpeaker ResNet34，片段级 1−cos | SID、ASV 对照 |
| multi.yaml | Whisper + WeSpeaker | 首轮多教师实验 |
| frame_speaker.yaml | WavLM L23 逐帧 1−cos + WeSpeaker | HoliTok 风格对照 |
| acoustic.yaml | WavLM L1 逐帧 1−cos | 检查浅层声学信息 |
| wave.yaml | 干净波形，逐采样点平均绝对误差 | RobustDistiller 风格对照 |
| all_heads.yaml | L1、Whisper、WeSpeaker、轻量波形 | 排查连通性、损失与梯度 |

- [HoliTok 第 3 节公式 4](https://arxiv.org/pdf/2605.29948#page=5) 将帧级特征和句级说话人特征分别对齐。本实现保留该思路，换成 DeWavLM 表征和本地 WeSpeaker，说话人头使用时间均值与标准差拼接。各特征头独立使用 LayerNorm → Linear → GELU → Linear，隐藏层宽度与学生一致（1024）。帧级输入 1024 维，池化后说话人输入 2048 维。WavLM、Whisper、WeSpeaker 的输出分别为 1024、1280、256 维。以上具体维度与归一化是本项目的设计。Whisper 是额外加入的识别教师。没有接入 HoliTok 的 VAE 或语言模型训练。
- [RobustDistiller 第 2 节](https://arxiv.org/pdf/2302.09437#page=2) 用双向 LSTM、七层转置卷积和波形 L1。本实现按 WavLM 的卷积步幅反向上采样 320 倍，去掉尾部填充，保持采样点对齐。训练头可以从 z 预测波形，导出编码器时会移除该头。
- WavLM L1、L23、L24 共用一次 clean 前向。Whisper 使用片段实际长度的位置编码，未补满 30 秒，与标准长上下文提取有差异。默认两者均为每秒 50 帧，帧数不同时线性对齐 Whisper 特征。
- YAML 中仅列启用的目标，权重须为正。特征项各 0.1、旧版逐点波形项 1.0 是实验初值。训练日志保存加权总损失及各项原始损失。best_model.tar 统一按验证集 L24 MSE 选择。

## 主配置的四个训练头

L24 主损失直接对齐学生与冻结教师的连续特征，无额外参数。四个头共享 50 Hz 的学生 L24 表征，导出学生时均移除。

| 分支 | 结构与目标 | 权重 |
| --- | --- | --- |
| ASR | 逐帧 LayerNorm → Linear → GELU → Linear，CTC 预测当前片段的转写 | 0.1 |
| ER | 有效帧均值和标准差拼接，MLP 分类，交叉熵 | 0.1 |
| Speaker | 统计池化 + MLP，预测 clean WeSpeaker 256 维向量 | 0.1 |
| Waveform | 六级 AMP 波形解码器，多尺度 Mel、对抗和特征匹配 | 0.45、0.01、0.02 |

[HoliTok 第 3.3 节](https://arxiv.org/pdf/2605.29948#page=5) 用任务条件语言模型监督多种任务。这里仅取 ASR 和 ER 两个任务，使用独立 CTC 与分类头，未引入 Qwen、音频描述或声音事件检测。主配置不含 L23 或 Whisper。历史 `asr.yaml` 是单独的 Whisper 特征蒸馏对照。

### 标签接口

[任务头](models/auxiliary/tasks.py) 接收训练批次的 `info` 字典，当前数据管线不生成新增字段。无标签时独立跳过对应任务，训练与验证分别记录 `asr_count`、`er_count`。计数为零时不会报告该任务的平均损失。

| 字段 | 形状 | 约定 |
| --- | --- | --- |
| asr_tokens | [B,U] | 当前有效音频片段的整数序列，右侧填充。有效区不允许 CTC blank |
| asr_lengths | [B] | 目标长度，0 表示该样本没有转写。与 asr_tokens 同时提供或同时省略 |
| emotion_id | [B] | 整数类别从 0 开始，−100 表示缺少情绪标签 |
| feature_lengths | [B] | 可选，单位为学生帧，默认使用全部帧。只影响 ASR 和 ER |

`tasks.asr.vocab_size=257`、`blank_id=0` 和 `tasks.er.num_classes=5` 为可替换的接口默认值。未绑定分词器或类别表。CTC 要求有效帧数至少为目标长度加相邻重复数。不要将整句转写直接配给随机截取的短片段。

三套 HoliTok 配置显式设置 `upsample_initial_channel: 1536`。输入卷积核采用 9，保留 2 帧右上下文，使 16 kHz 解码器达到 127,824,120 个可训练参数。通道数和约 128M 规模对齐，输入、卷积核与步幅按 GSR 调整。旧 512 通道断点须用原运行保存的配置续训。

## 训练代码入口

| 文件 | 职责 |
| --- | --- |
| [teachers.py](models/auxiliary/teachers.py) | 冻结的 WavLM、Whisper、WeSpeaker 与 clean 目标 |
| [heads.py](models/auxiliary/heads.py) | 帧级、句级投影和可选波形分支 |
| [waveform.py](models/auxiliary/waveform.py) | 从学生表征预测单声道波形 |
| [losses.py](models/auxiliary/losses.py) | 计算各辅助项的原始损失 |
| [train_dewavlm.py](train/train_dewavlm.py) | 合并 L24 主损失、辅助权重、训练及检查点 |

## 主实验 · HoliTok 风格的对抗重建

推荐从 [holitok.yaml](configs/aux/holitok.yaml) 开始。学生只看到退化音频，L24 连续表征同时进入 ASR、ER、说话人头和波形解码器。只有教师、训练损失和判别器的真实分支读取 clean 音频。

```text
noisy → DeWavLM [B,T,1024] ┬→ MSE vs clean WavLM L24
                           ├→ ASR → CTC (optional labels)
                           ├→ ER → cross-entropy (optional labels)
                           ├→ stats + MLP → cosine vs clean WeSpeaker
                           └→ 6 × upsample + AMP → waveform [B,320*T]
                                                    ├→ multi-scale log-Mel
clean waveform ─────────────────────────────────────┴→ MPD + multi-scale sub-band CQT
                                                       ├→ adversarial loss
                                                       └→ feature matching
```

- [解码器](models/auxiliary/holitok.py) 的步幅依次为 5、4、2、2、2、2，通道数从 1536 每级减半至 24。每级并联卷积核为 3、7、11 的 AMP 残差块，膨胀率为 1、3、5。SnakeBeta 前后用 2 倍重采样和固定低通滤波。末层线性输出单声道波形。4 秒输入得到 200 帧和 64,000 点，非整帧尾部复制一帧后裁剪。训练按上采样级做梯度检查点以节省显存。
- [判别器](models/auxiliary/gan.py) 使用 5 个周期（2、3、5、7、11）和 3 个[子带 CQT 尺度](models/auxiliary/cqt.py)。CQT 从 55 Hz 起覆盖 7 个八度，每八度分别有 12、24、36 个频点，步长分别为 128、256、512。实部和虚部作为双通道输入。各八度先独立卷积，再联合评分。
- 每步先分离生成波形，单独更新 D 的 AdamW。随后冻结 D 参数，重新计算真实与生成分支，梯度经生成分支传入解码器和学生。D 的学习率跟随 G 的 warmup 和衰减曲线，乘以 `gan.lr_ratio`。验证时不更新 D。检查点的 `gan` 字段包含 D 参数和优化器状态。独立导出的学生不带解码器或判别器。

### 损失与配置

默认 `holitok.yaml` 的 G 总损失为

```text
L24_MSE + 0.1 * ASR_CTC + 0.1 * ER_CE + 0.1 * speaker_cos
        + 0.45 * mel + 0.01 * adversarial + 0.02 * feature_matching
```

- `mel` 为 64、128、256、512、1024 点窗的 log-Mel L1 均值。默认不用逐点波形 L1，如需叠加可在 `weights` 中加入 `waveform` 权重。
- `adversarial` 为各判别器对生成波形的最小二乘损失之和，目标为 1。`feature_matching` 为真实与生成分支的各层特征平均绝对误差之和。另行记录的 `discriminator` 包含真实分支目标 1、生成分支目标 0 的损失，只用于更新 D。
- 生成侧三项沿用 [HoliTok 表 7](https://arxiv.org/pdf/2605.29948#page=13) 的相对系数 45、1、2，本项目统一乘 0.01 作为与 L24 MSE 联训的起点。三项的实际影响还取决于损失归约和梯度大小。
- [HoliTok 原始解码器](https://arxiv.org/pdf/2605.29948#page=3) 用 25 Hz VAE 潜变量重建 48 kHz 音频。本项目适配为 50 Hz DeWavLM 输入、16 kHz 目标，使用自定义的输入投影、自定义 16 kHz CQT 判别器与非流式对称滤波。未训练 VAE 或接入语言模型。

## 轻量对照 · BiLSTM 波形头

`wave.yaml` 启用波形头和原始 L24 主目标。`all_heads.yaml` 同时启用三个特征头与波形头。`multi.yaml` 仅增加 Whisper 和 WeSpeaker 两个特征头。

```text
noisy 16 kHz → DeWavLM L24 [B,T,1024]  (50 Hz)
             → BiLSTM [B,T,256]         (128 per direction)
             → transpose [B,256,T]
             → 7 × ConvTranspose1d
             → [B,1,320*T+80] → crop → [B,L] → L1 vs clean
```

七层卷积的通道数依次为 256 → 128 → 64 → 32 → 16 → 8 → 4 → 1。卷积核为 2、2、3、3、3、3、10，步幅为 2、2、2、2、2、2、5。前六层使用 GELU，末层线性输出。整头共 1,272,069 个参数。双向 LSTM 会使用未来帧，适用于离线实验。

以 4 秒片段为例，200 帧产生 64,080 个采样点，保留前 64,000 点。对于尾部余数超过 80 点的非整帧片段，先复制最后一帧 LSTM 输出再解码和裁剪。预测头仅接收学生表征和目标长度，clean 波形仅参与计算损失。波形参数保存在训练检查点的 `heads` 下，键名前缀为 `wave.`。导出给 SUPERB 的学生不包含解码器。

[RobustDistiller 第 2 节](https://arxiv.org/pdf/2302.09437#page=2) 启发了这条辅助训练分支。作为对照，[HoliTok 第 3 节](https://arxiv.org/pdf/2605.29948#page=3) 用 BigVGAN 风格解码器将 25 Hz 潜变量重建到 48 kHz，[官方配置](https://github.com/bovod-sjtu/HoliTok/blob/main/holitok/presets.py) 的六级上采样倍率为 10、6、4、2、2、2。其训练包含多尺度 Mel、对抗和特征匹配损失。主实验的生成分支采用上文的 16 kHz 适配。

## d14 复现

先按 [D14.md](D14.md) 准备基础环境和数据。在 gapurgent 目录执行。setup_aux_d14.sh 使用机器已有的 OpenAI Whisper 和 pyannote WeSpeaker 权重，运行时不联网。需要更换来源时可设置 WHISPER_CKPT、WESPEAKER_CKPT。已有的目标文件会保留。其他机器需在训练环境安装 openai-whisper（这里为 20250625），说话人模型仅在首次转换时依赖 pyannote.audio。只跑 acoustic、wave 或 holitok_wave 时可跳过外部教师准备。

```bash
bash setup_aux_d14.sh
export LD_LIBRARY_PATH="${GAP_FFMPEG:-$HOME/miniconda3/envs/longaudio_agent}/lib:${LD_LIBRARY_PATH:-}"
../gap-env/bin/python -m unittest discover -s tests -v
../gap-env/bin/python check_aux.py -A configs/aux/holitok.yaml --steps 3
bash run_d14.sh dewavlm smoke cpu configs/aux/holitok.yaml
bash run_d14.sh dewavlm urgent cpu configs/aux/holitok_multi.yaml
bash run_d14.sh dewavlm smoke cpu configs/aux/all_heads.yaml
bash run_d14.sh dewavlm urgent cpu configs/aux/multi.yaml
```

check_aux.py 在真实验证片段上测新初始化的预测头。ratio 表示加权辅助项在 z 处的梯度范数除以主项梯度范数，cos 表示两个梯度方向的余弦。它用于确认梯度通路和初始量级，不能预测训练后的效果。

## 首轮建议

以相同的种子、数据管线和更新步数在 holitok 配置中分别启用或关闭 tasks.asr 和 tasks.er，对照两种任务的影响。观察 PR 的 PER、SID 的准确率、ASV 的 EER 和 ER 的准确率。保留 ER 做迁移检查。单独比较 acoustic 和 wave 对同一声码器重建的影响，先确认退化与 clean 的时间对齐。若输入包含时移或变速，波形损失对相位和错位很敏感。

```bash
# GPU 4 空闲时，先做短测
bash run_d14.sh dewavlm smoke 4 configs/aux/holitok.yaml
# 正式训练示例，train-urgent 可切换到原管线
bash run_d14.sh dewavlm train 4 configs/aux/holitok.yaml
```

也可以用训练模块的 -A 参数指定 YAML。运行目录附加配置名和时间，合并配置保存在 config.yaml。续训时使用相同的辅助配置，并在基础配置里设置 trainer.resume 和原来的 resume_datetime。含特征头的运行会记录 `feature_version: ln_mlp_cosine_v2`。旧版 256 维特征头的训练断点应在 `3f5edfd` 版本续训，旧学生仍可用原脚本导出。纯波形和基线配置保持不变。检查点的 model 保存学生，heads 保存预测头，辅助教师权重从本地重新加载。导出方式见[主说明](../README.md)，将 run 指向对应实验目录即可。
