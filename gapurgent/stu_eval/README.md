# 固定 StuPASE 后端的表征评测

把同一条退化语音交给不同的语义编码器，观察语音内容、说话人身份、背景噪声和感知质量怎样变化。该实验和五项探针分别报告。一个学生在固定后端表现变差，也可能是输出分布与后端训练时的分布不匹配。

## 对照设置

1. `noisy` 直接测输入，`dewavlm_r` 使用 Cisco 发布版 StuPASE。候选模型使用 `export_dewavlm.py` 导出的 WavLM-Large 兼容文件，训练中的原始检查点需要先导出。只从可信来源读取 PyTorch 权重。
2. 同一个 [StuPASE 实例](https://github.com/cisco-open/pase/blob/45614efae73dc49bf36018d1ca6a9319b3050038/stupase/models/stupase.py) 只替换 DeWavLM-R。所有参数冻结，CFM、Mel 声码器、带噪 Mel 条件及采样参数保持不变。按官方代码用单句 L24，保留 StuPASE 自身的归一化，关闭 PLC。探针的 LAYER 选项不影响这里。
3. 复用 URGENT non_blind 的 1,023 对整句录音、转写和语言标注。转到单声道 16 kHz，参考语音只用于评分。每个样本的 CFM 初始噪声由全局种子 34 和录音 ID 决定。默认 8 步、CFG 0.5、sway −1，输出峰值与输入一致。不按系统删除样本。更换测试集时不要混用结果。
4. 该方案衡量固定生成器对编码器的适配效果。若后续重新训练 CFM 或声码器，需要单独报告。

## 准备

从仓库根目录运行 `git submodule update --init reference/pase`。以下命令从 `gapurgent/` 运行。

```bash
source ../gap-env/bin/activate
# 新环境在基础依赖之上安装 requirements-stu.txt
python -m stu_eval.assets --download
python -m stu_eval.assets
```

下载命令获取 [Interspeech 2026 论文](https://www.isca-archive.org/interspeech_2026/rong26_interspeech.html)、[Cisco 发布权重](https://huggingface.co/cisco-ai/stupase/tree/539963f425ae201ac8c379b6480e3b182a4840ad) 和 DNSMOS，并校验 SHA-256。普通评测只读本地文件。论文保存在 `../reference/papers/StuPASE-Interspeech-2026.pdf`。三份发布权重放在 `../weights/stupase/`。发布版经过重新训练，噪声来源与原论文不同，原论文表格不能直接充当 URGENT 基线。

D14 脚本额外读取 `../weights/dnsmos/sig_bak_ovr.onnx`、`../weights/wespeaker_resnet34.ts` 和 `../weights/whisper-large-v3.pt`。另见[权重说明](../WEIGHTS.md)。测试根目录默认与五项探针相同，支持 `URGENT_TEST` 覆盖。

## 运行

```bash
# 两条录音检查链路，英语和中文各一条。每次使用新输出目录。
bash stu_eval/run_d14.sh ../weights/gap/DeWavLM-Omni.pt ../runs/stu-smoke cpu smoke

# 正式评测 1,023 条。参数依次为导出权重、输出目录、设备编号、运行规模。
bash stu_eval/run_d14.sh ../weights/my_dewavlm.pt ../runs/stu-student 0 quick

# 一次比较多个编码器，共享同一组对照
python -m stu_eval --device cuda:0 --out ../runs/stu-compare \
    --encoder omni ../weights/gap/DeWavLM-Omni.pt \
    --encoder student ../weights/my_dewavlm.pt \
    --dnsmos ../weights/dnsmos/sig_bak_ovr.onnx \
    --speaker ../weights/wespeaker_resnet34.ts --whisper ../weights/whisper-large-v3.pt
```

直接调用 Python 入口时，三个额外评分模型均可选。未指定的指标不计算，基础指标为与五项探针相同的 80 维对数 Mel MAE。正式对比使用同一组评分模型和同一精度。

## 查看结果

`config.json` 保存代码版本、模型路径和校验值、设备、采样与数据配置。每个系统的 `utterances.jsonl` 保存录音 ID、采样种子、音频指纹和逐句分数。增强音频为 16 kHz 浮点 WAV，按记录中的 file 字段定位。全部系统评分并检查配对一致后生成 `results.md` 对照表和 `results.json` 结构化结果。

- `scores` 是绝对结果，`delta_vs_dewavlm_r` 为各系统减去同一次运行的发布版，`by_language` 提供分语言结果。
- `dnsmos_sig`、`dnsmos_bak`、`dnsmos_ovrl` 采用 [Microsoft DNSMOS P.835](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py) 的非个性化校准，越高越好。
- `speaker_cosine` 为 [WeSpeaker](https://github.com/wenet-e2e/wespeaker) 与干净参考的说话人余弦相似度，越高越好。和论文的说话人模型不同。
- `wer_pct` 汇总英、德、法、西语的词错误率，`cer_pct` 只计算中文字符错误率。使用 Whisper large-v3、已知语言、温度 0 和 BasicTextNormalizer，按总编辑数除以总参考单元数。两者越低越好，差值单位为百分点。
- `mel_mae` 越低越好。建议同时观察内容错误率和感知指标，避免把音质提升伴随的内容错误误判为全面改善。
