# DeWavLM 主实验权重清单

适用于 [holitok.yaml](configs/aux/holitok.yaml) 和 [D14 基础训练配置](configs/d14_dewavlm.yaml)。从 `gsr/gapurgent` 运行，所有权重存放在与主实验目录平级的 `gsr/weights/`。仓库只跟踪代码、配置和文档。

## 主配置必需文件

| 模型及来源 | 作用 | 路径（相对 gapurgent） |
| --- | --- | --- |
| [Microsoft WavLM Large](https://github.com/microsoft/unilm/tree/master/wavlm) | 学生初始化和冻结的 clean L24 教师，共用原始 PyTorch 检查点 | `../weights/WavLM-Large.pt` |
| [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/main) | ASR、ER 共用的可训练文本解码器，使用基座版 | `../weights/Qwen2.5-0.5B/model.safetensors` |
| 同一 Qwen 版本的配置与分词器 | 构建模型、将转写及情绪名称编码为目标 token | `../weights/Qwen2.5-0.5B/` 下的 `config.json`、`tokenizer.json`、`tokenizer_config.json` |
| [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/main) | 冻结说话人教师，输出 192 维 x-vector | `../weights/spkrec-ecapa-voxceleb/embedding_model.ckpt` |

Qwen 目录与说话人文件分别由 `supervision.qwen_path` 和 `speaker_path` 指定。主配置会在构建模型时加载 Qwen，即使当前批次没有 ASR 或 ER 标签也需要本地权重。ECAPA-TDNN 是本项目选用的教师，HoliTok 论文未明确训练用的 x-vector 检查点。

## 离线检查

```bash
cd gsr/gapurgent
bash setup_aux_d14.sh
```

脚本逐项打印 `present` 或 `missing`，缺少文件时返回非零退出码。检查只验证文件存在且非空，不下载或改写权重。加载模型时再检查参数兼容性。基础环境见 [D14.md](D14.md)，附加依赖见 [requirements-aux.txt](requirements-aux.txt)。

## 从头训练与可选对照

- [HoliTok SuperviseEncoder](https://github.com/bovod-sjtu/HoliTok/blob/5838bdaeff2baab73b2c693ec0b36118c3b06c4d/holitok/runtime/semantic.py)、投影层、任务标识、说话人预测头、波形生成器及判别器均随机初始化，无需 HoliTok 的 `model.pt` 或 `semantic.pt`。
- [holitok_multi.yaml](configs/aux/holitok_multi.yaml) 使用 Whisper 和 ECAPA，另需 OpenAI Whisper 的 `../weights/whisper-large-v3.pt`。该对照不加载 Qwen。可用 `bash setup_aux_d14.sh configs/aux/holitok_multi.yaml` 核对。
- [holitok_wave.yaml](configs/aux/holitok_wave.yaml) 仅增加波形生成和对抗训练，预训练权重只需 WavLM Large。
- ASR、ER 的标签字段、缺标注行为、训练损失和断点兼容性见 [辅助训练说明](AUXILIARY.md)。导出给 SUPERB 的学生不包含训练用辅助模块。

## StuPASE CFM

从头训练只需现有的 `../weights/gap/DeWavLM-Omni.pt` 或导出的 GSR 学生。`python -m stu_eval.assets --download --skip-cfm` 获取论文、[Mel 声码器](https://huggingface.co/cisco-ai/stupase/tree/539963f425ae201ac8c379b6480e3b182a4840ad) 和 DNSMOS。需要发布版 CFM 初始化或对照时去掉 `--skip-cfm`。详见 [CFM 训练与评测](stu_eval/README.md)。

D14 完整评分还使用本地 [Whisper large-v3](https://github.com/openai/whisper) 的 `../weights/whisper-large-v3.pt` 和 [WeSpeaker](https://github.com/wenet-e2e/wespeaker) 的 `../weights/wespeaker_resnet34.ts`。后者接受 80 维 Kaldi fbank，输出说话人嵌入。候选编码器使用 `export_dewavlm.py` 的导出文件，路径错误或结构不匹配时停止评测。
