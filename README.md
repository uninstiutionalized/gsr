# GSR

DeWavLM-Omni 表征蒸馏、GAP-URGENet 语音增强和 SUPERB 下游评测。主分支为 `cgy_dev`。

- [训练与数据准备](gapurgent/D14.md)
- [主实验权重清单与离线检查](gapurgent/WEIGHTS.md)
- [DeWavLM 多教师预测头与 HoliTok 风格对抗重建](gapurgent/AUXILIARY.md) · [主配置](gapurgent/configs/aux/holitok.yaml)
- [URGENT 2026 退化语音探针 · Clean F0、清浊音与 Mel](gapurgent/probes/README.md)
- [SUPERB 数据划分与运行说明](gapurgent/superb/README.md)
- [上游项目与版本](reference/README.md)

## 在 d14 上运行

```bash
git clone --recurse-submodules -b cgy_dev git@github.com:uninstiutionalized/gsr.git
cd gsr/gapurgent
bash setup_d14.sh
python_cmd=../gap-env/bin/python
"$python_cmd" superb/configure.py
bash superb/run.sh check
```

新目录需要按 D14.md 准备清单和权重。数据、训练输出、运行环境与权重均不进入 Git。共享语料按服务器路径读取。

## 单卡短测

下列命令使用物理 GPU 4。若该卡被占用，请修改卡号。

```bash
bash run_d14.sh dewavlm smoke 4
run=$(ls -td ../runs/dewavlm_smoke_20* | head -1)
../gap-env/bin/python export_dewavlm.py "$run/checkpoints/model_001.tar" "$run/omni.pt"
for task in pr sid asv er1; do
    bash superb/run.sh "$task" 4 "$run/omni.pt" smoke || break
done
```

短测只跑两个更新步，检查反向传播和检查点写入。ASV 取八位说话人的小样本，VAD 缓存与正式实验隔离。ER 短测使用第 1 折。正式实验去掉末尾的 smoke，ER 跑完 er1 到 er5 后取平均。短测结果不能作为论文指标。
