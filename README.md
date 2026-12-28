# GSR

DeWavLM-Omni 表征蒸馏与 GAP-URGENet 语音增强。开发分支为 `cgy_dev`。

**当前实验**　[五项 L24 探针运行指南](AGENTS.md) · [数据划分、训练预算与指标](gapurgent/probes/README.md)

## 新环境

```bash
git clone --recurse-submodules -b cgy_dev git@github.com:uninstiutionalized/gsr.git
cd gsr/gapurgent
bash setup_d14.sh
```

按 [D14 环境与数据准备](gapurgent/D14.md) 和 [权重清单](gapurgent/WEIGHTS.md) 准备本地资源。数据、环境和实验输出不进入 Git。

## 其他实验与参考

- [主模型训练与导出](gapurgent/D14.md#训练与导出)
- [多教师与对抗重建消融](gapurgent/AUXILIARY.md) · [HoliTok 配置](gapurgent/configs/aux/holitok.yaml)
- [独立 SUPERB 基准](gapurgent/superb/README.md)，用于 ASV 和五折 ER 等对照实验
- [上游项目与版本](reference/README.md)
