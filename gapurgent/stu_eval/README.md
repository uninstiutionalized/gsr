# 在 GSR 中使用 StuPASE CFM

GSR 复用 [StuPASE 的条件流匹配模型](https://github.com/cisco-open/pase/tree/45614efae73dc49bf36018d1ca6a9319b3050038/stupase/models/flow)。训练时只读取上游的 `cfm_config` 模型参数，数据、加噪、编码器、优化器和训练循环由 GSR 提供。合成时再加载 Mel 声码器。方法见 [Interspeech 2026 论文](https://www.isca-archive.org/interspeech_2026/rong26_interspeech.html)。

## 训练 CFM

从仓库根目录运行 `git submodule update --init reference/pase`。以下命令从 `gapurgent/` 执行。D14 的 GAP 环境已经具备依赖，新环境按 [requirements-stu.txt](../requirements-stu.txt) 补充训练依赖。

```bash
bash run_d14.sh cfm urgent cpu       # GAP URGENT 短测
bash run_d14.sh cfm smoke cpu        # Dream 短测
bash run_d14.sh cfm train-urgent 0   # GAP URGENT 正式训练
bash run_d14.sh cfm train 0,1        # Dream 正式训练，两卡
```

- 训练沿用主训练的 16 kHz noisy/clean 配对和验证集。正式训练使用 4 秒片段。冻结的 GSR 编码器仅接收 noisy 波形，在线提取 L24 的 1,024 维条件，沿用 GSR 编码器的单句归一化。此设置与五项探针的取层和归一化配置相互独立。CFM 用带噪 Mel 和表征作条件，学习恢复干净 Mel，只有 CFM 接收梯度。
- [默认配置](../configs/stu_cfm.yaml) 使用 DeWavLM-Omni，CFM 随机初始化。无需发布版 CFM、声码器或评分模型。正式 GAP URGENT 配置沿用主训练预算，每轮 40,000 条、全局 batch 80、500 次更新，共 200 轮。这个预算可单独调整。
- 每次运行在 `../runs/cfm*_<时间>/` 中保存合并后的配置、编码器 SHA-256、TensorBoard 日志和检查点。用验证集的 flow loss 选择 `checkpoints/best_model.tar`。最新的 `model_*.tar` 包含优化器和学习率调度器状态。

换学生时复制默认配置，修改 `encoder`，再把文件作为第四个参数传入，例如 `bash run_d14.sh cfm train-urgent 0 configs/my_cfm.yaml`。一个小规模实验可以这样写。

```yaml
encoder: ../weights/my_dewavlm.pt  # export_dewavlm.py 导出的 WavLM-Large 兼容文件
init_cfm: null
overrides:
  trainer:
    epochs: 2
```

设置 `init_cfm` 为已训练的 GSR 检查点或 `../weights/stupase/CFM.pt` 可从已有模型重新开始优化。断点续训时使用相同编码器和原配置，在 `overrides.trainer` 中设置 `resume: true` 和 `resume_datetime`，时间字符串取自原目录名，`epochs` 表示本次追加的轮数。

## 固定后端比较不同表征

先选定一个训练充分的 CFM 检查点。以下例子中把 `CFM` 和 `STUDENT` 改为实际路径，每次使用新输出目录。

```bash
source ../gap-env/bin/activate
# 新环境准备论文、Mel 声码器和 DNSMOS。使用自己的 CFM 时可跳过发布权重。
python -m stu_eval.assets --download --skip-cfm
CFM=../runs/cfm_urgent_YYYY-MM-DD-HHhMMmSSs/checkpoints/best_model.tar
STUDENT=../weights/my_dewavlm.pt
bash stu_eval/run_d14.sh "$STUDENT" ../runs/stu-smoke cpu smoke "$CFM"
bash stu_eval/run_d14.sh "$STUDENT" ../runs/stu-test 0 quick "$CFM"
```

`smoke` 取英语、中文各一句，`quick` 评测 URGENT non_blind 的 1,023 条完整录音。测试根目录和五项探针一致，可用 `URGENT_TEST` 覆盖。D14 脚本还会加载本地的 [WeSpeaker 和 Whisper large-v3](../WEIGHTS.md)。需要 [Cisco 发布的 CFM](https://huggingface.co/cisco-ai/stupase/tree/539963f425ae201ac8c379b6480e3b182a4840ad) 时，下载命令去掉 `--skip-cfm`，脚本省略第五个参数即可选用。只从可信来源加载权重。

`noisy` 是原始输入，`baseline` 默认为 DeWavLM-Omni，`student` 是导出的学生。固定同一个 CFM 和声码器，每句按录音 ID 和种子 34 生成相同的初始噪声，采样 8 步、CFG 0.5、sway −1。参考语音只用于评分。直接运行 `python -m stu_eval --help` 可查看 `--baseline`、可重复的 `--encoder NAME PATH`、`--cfm` 和可选指标参数。

`results.md` 和 `results.json` 汇总整体及分语言结果。`delta_vs_baseline` 为各系统减去本次基线。模型版本和校验值在 `config.json`，逐句分数和音频路径在各系统的 `utterances.jsonl`。

- 英、德、法、西语的 WER 和中文 CER 分开计算，越低越好，差值单位为百分点。对数 Mel MAE 越低越好。
- [DNSMOS](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py) 的 SIG、BAK、OVRL 和 WeSpeaker 与干净参考的余弦相似度越高越好。说话人模型与论文不同。

固定后端衡量新表征能否直接改善已有增强系统。若 CFM 只见过 Omni，学生掉分可能来自条件分布变化。为每个编码器分别训练 CFM 时，应固定训练预算并单独报告结果。
