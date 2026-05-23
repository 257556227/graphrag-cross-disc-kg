# 多基线横向对比实验方案

## 1. 实验设置

### 1.1 数据集
- **数据集**: WN18RR
- **任务**: 知识图谱补全（链接预测）
- **评估协议**: filtered ranking（标准benchmark协议）

### 1.2 训练配置
- **Epochs**: 15
- **Batch Size**: 256
- **优化器**: Adam (lr=0.001)
- **嵌入维度**: 256（除非特别说明）
- **损失函数**: 根据模型类型选择（margin-based / cross-entropy）

---

## 2. 已有基线结果

| 模型 | MRR | Hits@1 | Hits@3 | Hits@10 | 状态 |
|------|-----|--------|--------|---------|------|
| TransE | 0.160 | 0.044 | 0.210 | 0.394 | 完成 |
| RotatE | 0.184 | 0.100 | 0.212 | 0.332 | 完成 |
| CompEx | 0.412 | 0.387 | 0.426 | 0.450 | 完成 |
| R-GCN | 0.184 | 0.052 | 0.260 | 0.462 | 完成 |
| C-TWD-KGE (TransE base) | 0.197 | 0.029 | 0.319 | 0.484 | 完成 |
| C-TWD-CompEx v2 | 0.268 | 0.251 | 0.272 | 0.299 | 完成 |
| C-TWD-CompEx v3 | 0.251 | 0.223 | 0.264 | 0.293 | 完成 |

---

## 3. 待实现基线

### 3.1 SimKGC
- **类型**: BERT-based
- **方法**: 使用预训练语言模型编码实体/关系描述
- **预期MRR范围**: 0.30-0.45
- **实现方式**: 基于 `third_party/SimKGC` 框架
- **关键特性**: 文本编码、负采样策略

### 3.2 RAA-KGC
- **类型**: 待研究
- **方法**: 需进一步调研论文
- **预期MRR范围**: 待定
- **实现方式**: 可能需要额外实现

### 3.3 kg-BERT
- **类型**: BERT-based alternative
- **方法**: 将三元组作为BERT输入进行分类
- **预期MRR范围**: 0.25-0.40
- **实现方式**: 基于BERT的知识图谱补全

---

## 4. 评估指标

| 指标 | 描述 | 计算方式 |
|------|------|----------|
| **MRR** | Mean Reciprocal Rank | 所有正确实体的排名倒数均值 |
| **Hits@1** | 前1准确率 | 排名=1的正确实体比例 |
| **Hits@3** | 前3准确率 | 排名<=3的正确实体比例 |
| **Hits@10** | 前10准确率 | 排名<=10的正确实体比例 |

---

## 5. 训练脚本模板

每个基线模型使用统一模板:

```python
"""
{BASELINE_NAME} baseline training script for WN18RR
"""
import sys, torch, json, time, logging
from pathlib import Path

# 配置
CONFIG = {
    "model_name": "{BASELINE_NAME}",
    "dataset": "WN18RR",
    "epochs": 15,
    "batch_size": 256,
    "embedding_dim": 256,
    "learning_rate": 0.001,
    "margin": 1.0,  # for margin-based models
}

# 训练流程
def train_model():
    # 1. 加载数据
    # 2. 初始化模型
    # 3. 训练循环
    # 4. 评估并记录结果
    pass

if __name__ == "__main__":
    # 执行训练和评估
    pass
```

---

## 6. 实验执行顺序

### Phase 1: 已有基线验证
1. TransE - 已完成
2. RotatE - 已完成
3. CompEx - 已完成
4. R-GCN - 已完成

### Phase 2: C-TWD变体
5. C-TWD-KGE (TransE base) - 已完成
6. C-TWD-CompEx v2 - 已完成
7. C-TWD-CompEx v3 - 已完成

### Phase 3: 新增基线（待实现）
8. SimKGC - BERT-based知识图谱补全
9. RAA-KGC - 待研究
10. kg-BERT - BERT-based替代方案

---

## 7. 汇总脚本

创建一个统一脚本 `run_all_baselines.py` 用于:
1. 按顺序运行所有基线
2. 收集评估结果
3. 生成对比表格

```python
"""
Run all baseline experiments and generate comparison table
"""
import json
from datetime import datetime

RESULTS = {
    "timestamp": datetime.now().isoformat(),
    "dataset": "WN18RR",
    "metrics": ["MRR", "Hits@1", "Hits@3", "Hits@10"],
    "baselines": {}
}

def add_result(name, mrr, h1, h3, h10):
    RESULTS["baselines"][name] = {
        "MRR": mrr, "Hits@1": h1, "Hits@3": h3, "Hits@10": h10
    }

def generate_table():
    """生成Markdown格式对比表格"""
    table = """
| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|-------|-----|--------|--------|---------|
"""
    for name, metrics in RESULTS["baselines"].items():
        table += f"| {name} | {metrics['MRR']:.4f} | {metrics['Hits@1']:.4f} | {metrics['Hits@3']:.4f} | {metrics['Hits@10']:.4f} |\n"
    return table

if __name__ == "__main__":
    # 添加已知结果
    add_result("TransE", 0.160, 0.044, 0.210, 0.394)
    add_result("RotatE", 0.184, 0.100, 0.212, 0.332)
    add_result("CompEx", 0.412, 0.387, 0.426, 0.450)
    add_result("R-GCN", 0.184, 0.052, 0.260, 0.462)
    add_result("C-TWD-KGE", 0.197, 0.029, 0.319, 0.484)
    add_result("C-TWD-CompEx v2", 0.268, 0.251, 0.272, 0.299)
    add_result("C-TWD-CompEx v3", 0.251, 0.223, 0.264, 0.293)

    print(generate_table())
```

---

## 8. 预期时间

| 模型 | 训练时间 | 评估时间 |
|------|----------|----------|
| TransE | ~5min | ~2min |
| RotatE | ~6min | ~2min |
| CompEx | ~7min | ~2min |
| R-GCN | ~10min | ~3min |
| SimKGC | ~30min | ~5min |
| kg-BERT | ~25min | ~5min |

---

## 9. 注意事项

1. **评估协议**: 必须使用 filtered ranking，避免错误候选实体排名虚假提升
2. **负采样**: 使用统一策略确保公平比较
3. **随机种子**: 设置固定种子确保可复现性
4. **硬件**: 所有实验在相同GPU上运行