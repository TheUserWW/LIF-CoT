# LIF-CoT

**Layerwise Injection and Feedback：逐层注入与连续反馈推理。**

LIF-CoT 是原工作名称 **CocoMind** 的公开名称。模型把 Implicit CoT 的逐层状态
注入放进 Coconut 风格的连续反馈循环：每个位置由 Emulator 预测各层状态，经
Student 的投影 MLP 注入后，再把 Student 的最终归一化隐藏状态写入下一个连续位置。

本仓库提供核心研究代码、配置和测试。尚未确立优于基线的性能结论；完整对照实验仍在进行。
数据、权重、训练日志和本机自动化脚本不随本仓库发布。

## 两阶段训练

1. **第一阶段**：依次训练 Teacher、接收教师状态的 Student、预测教师状态的
   Emulator，以及无显式 CoT 的耦合系统。默认耦合策略 B 冻结 Student、训练 Emulator。
2. **第二阶段**：加载独立评估过的第一阶段权重，逐步用 0、2、4、6 个连续位置
   替换显式步骤，最后只保留连续位置和答案。默认策略 A 冻结 Emulator，只更新
   Student 骨干与其投影 MLP。

冻结 Emulator 权重不会切断其连续输入的梯度。第二阶段只使用剩余 CoT 和答案的交叉熵，
不再计算教师状态蒸馏损失。连续位置数由程序指定；起止标记不代表模型自主决定何时停止思考。

## 快速运行

使用 Python 3.12，推荐 Linux / WSL2。训练需要 CUDA GPU。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dev]'
python scripts/prepare_backbone.py
python scripts/prepare_demo.py
python -m lif_cot train --config configs/smoke.yaml --run-dir outputs/demo
```

最小演示使用自生成的算术数据，仅验证训练、评估与 checkpoint 链路，不是性能实验。

```bash
python -m pytest -q
python scripts/fetch_references.py  # 可选：下载上游对齐测试需要的参考代码
python -m pytest -q
HYBRID_CUDA_TESTS=1 python -m pytest -q tests/test_cuda_training.py
```

若输入未下载，依赖它们的上游参考测试和全数据判分测试会明确跳过。

## 原始 GSM8K

```bash
python scripts/fetch_gsm8k.py
python scripts/prepare_gsm8k_research.py
python -m lif_cot train --config configs/gsm8k_research.yaml --run-dir outputs/gsm8k-full
```

原始数据分为 6973 条训练、500 条验证与 1319 条测试。历史小样本 pilot 使用了
增强数据池；如需该来源，下载时显式添加 `--augmented`。所有数据均另行下载与校验。

2026-11-27 有效性审计发现，上游 `train_no_aug.txt` 实际为自然语言推理文本。
v2 已改为在所有划分中提取官方 `<<算式>>` 标注；缺少标注的题目保留为空步骤。
此前把单词当作步骤的全量运行不能作为原定实验的证据，须使用新目录重跑。
本次修正不改变模型架构或训练算法。

详细架构、安装、课程、恢复、基线及代码位置见 [英文说明](README.md)。
