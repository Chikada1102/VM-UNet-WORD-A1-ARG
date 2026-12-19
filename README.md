# VM-UNet · WORD A1 + ARG

本仓库保存 WORD 腹部多器官分割实验中 A1 + ARG 的训练代码与聚合结果。A1 表示采用 WORD 训练策略的 VM-UNet，ARG 为编码器中的解剖关系模块。两组均从 VMamba Small 预训练权重独立训练，随机种子为 42。

## 测试结果

| 模型 | 最佳轮次 | 验证 Dice (%) | 测试 Dice (%) ↑ | HD95 (mm) ↓ |
| --- | ---: | ---: | ---: | ---: |
| A1 | 280 | 85.63 | 86.3421 | 7.9074 |
| A1 + ARG | 290 | 85.58 | 86.2632 | 8.0504 |

使用 20 例验证集平均 Dice 选择权重，再在 30 例测试病例、16 个前景器官上计算平均值。该次 ARG 的 Dice 下降 0.079 个百分点，HD95 增加 0.143 mm。结果仅对应一次种子配对。

- [逐器官对比](results/comparison.csv)中的差值按 ARG 减去 A1 计算。
- [测试汇总](results/arg/test_summary.json)和[逐器官结果](results/arg/test_metrics_per_organ.csv)中的 Dice 为 0 至 1 的比例。若预测或标注为空，本实验按 Dice 0、HD95 50 mm 计分。
- [训练曲线数据](results/arg/history.csv)由训练日志提取，每 10 轮验证一次。[最佳验证结果](results/arg/best_val_summary.json)来自第 290 轮，名称以 val_ 开头的指标来自第 300 轮。
- [训练配置](results/arg/config_word_boundary.json)已将机器路径替换为相对路径。[梯度检查](results/arg/module_audit_word.csv)记录前 3 次更新。

## 相对 VM-UNet 的修改

| 文件 | 修改内容 |
| --- | --- |
| [train_word_vm_adapt.py](train_word_vm_adapt.py) | A1 基线。按器官均衡采样、温和二维增强、前景 Dice 和交叉熵、AdamW 与余弦学习率。 |
| [train_word_boundary.py](train_word_boundary.py) | 多变体训练入口。本实验选择 arg，保留 A1 主损失，加入 0.1 倍语义辅助损失和 0.05 倍器官存在性损失。 |
| [vmunet.py](models/vmunet/vmunet.py) 和 [vmamba.py](models/vmunet/vmamba.py) | 在第 3 个编码阶段的最后一个块安装 ARG，将关系反馈加到选择性扫描的 B、C 参数。 |
| [arg_vss.py](models/vmunet/arg_vss.py) 和 [arg_losses.py](arg_losses.py) | ARG E2，以 17 类语义预测和 16 个器官存在概率建模 120 个器官对。辅助标签来自增强后的掩膜。 |
| [train_word.py](train_word.py) 和 [fast_word_metrics.py](fast_word_metrics.py) | 模型构建、体数据推理与评估。保留预测和真值的联合前景，裁去外围背景，并行计算器官指标。 |

保留了原实验共用入口及其依赖。**直接运行 train_word_boundary.py 默认选择 full**，请用下方脚本固定为 arg。本次未启用 MAF、IBR、P3B 或测试时增强。

## 复现

原环境为 Linux、Python 3.8.20、RTX 4090 D、torch 1.13.0+cu117、torchvision 0.14.0+cu117、causal-conv1d 1.0.0、mamba-ssm 1.0.1、triton 2.0.0。先准备匹配 PyTorch 与 CUDA 的扩展，再安装 requirements.txt 中的依赖。评估默认使用 4 个 CPU 工作进程，容器需提供足够的共享内存。

自行准备有权使用的 WORD 数据和 VMamba Small 初始权重。将 imagesTr、labelsTr、imagesVal、labelsVal、imagesTs、labelsTs 放在 data/WORD/raw/ 下。沿用原始 100/20/30 划分，训练集统计量用于 CT 归一化。测试需要对应标注。

```bash
python -m pip install -r requirements.txt
python prepare_word.py
# 将 vmamba_small_e238_ema.pth 放在 pre_trained_weights/ 下
sha256sum -c pretrained.sha256
OUT=runs/smoke bash run_arg.sh smoke
bash run_arg.sh train
bash run_arg.sh test
```

训练输入为 512 × 512，每轮 100 次优化器更新，共 300 轮。每个微批 4 张，累积 2 次梯度，有效批量为 8。初始设定学习率 0.0003，预热 5 轮，启用 AMP。输出保存在 runs/arg/ 下，测试默认读取 best.pt。可通过 CHECKPOINT 指定本机可信的检查点。不要把公开报告目录当作训练输出目录。

复跑 A1 对照组可使用以下命令。

```bash
python train_word_vm_adapt.py --mode train --amp --seed 42 --epochs 300 --steps-per-epoch 100 --lr 0.0003 --warmup-epochs 5 --output runs/a1
python train_word_vm_adapt.py --mode test --checkpoint runs/a1/best.pt --output runs/a1
```

仓库不包含原始 CT、标签、逐病例记录或预测体数据。初始权重及本次训练权重的 SHA-256 分别见 [pretrained.sha256](pretrained.sha256) 和 [weights.sha256](results/arg/weights.sha256)。

## 来源

基于 [VM-UNet](https://github.com/JCruan519/VM-UNet) 修改，保留[上游许可](LICENSE_VMUNET)。本仓库中的 WORD 训练适配、ARG 集成及评估调整见上表。数据集与预训练权重遵循各自的使用条件。
