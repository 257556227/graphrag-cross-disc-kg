# 项目概述

基于多源数据挖掘的跨学科知识关联方法研究（学术论文项目）

## 核心架构

```
输入数据
├── position_extract.csv/txt  (招聘岗位数据：职位名称、薪资、技能要求、专业要求)
└── encoding_result.txt       (政策文本，扎根理论编码结果)

        ↓

GraphRAG 2.0 + Qwen3-8B + BGE-large-zh
├── 文本切分
├── 实体关系三元组抽取 (prompt: extract_graph.txt)
├── Leiden 社区检测
└── LLM 社区摘要生成

        ↓

C-TWD-KGE 知识图谱表示学习
├── 社区正则化损失函数
└── 三支决策自增强迭代

        ↓

跨学科知识关联分析
```

## 项目结构

```
graphrag/
├── config/                     # 配置文件
│   ├── servers.json           # 远程服务器配置
│   ├── servers.json.example   # 配置模板
│   ├── ssh_config             # SSH Host 配置参考
│   └── check_remote.py        # 远程检查脚本
├── prompts/                    # Prompt 模板
│   ├── prompts-chinese/        # 中文版 (主用)
│   └── prompts1-4/            # 对比实验版本
├── 数据12/                    # 数据文件
│   ├── position_extract.csv   # 招聘数据
│   └── encoding_result.txt    # 政策编码结果
├── 步骤.assets/               # 文档图片
├── 云服务器部署简述.assets/   # 部署图片
├── GLM4_for_label.py          # GLM4 标注脚本
├── qwen3_park_analysis1.py    # Qwen3 分析脚本
└── 大体逻辑.md               # 项目总体逻辑
```

## 远程服务器

| 项目 | 值 |
|------|-----|
| **地址** | connect.westc.seetacloud.com:47709 |
| **路径** | /root/autodl-tmp/graphrag2/ |
| **GPU** | RTX 4080 SUPER, 32GB |
| **磁盘** | 50GB, 可用 7.4GB |
| **代码** | GraphRAG v2.7.0 (官方库) |

## 论文章节规划

### 第三章：GraphRAG + Qwen3-8B 实体关系抽取
- [x] 农业政策、招聘岗位等 txt 原始文本
- [x] 调用 Qwen3-8B 抽取三元组
- [x] Leiden 算法社区聚类（GraphRAG 内置，1493 社区，4 层）
- [x] LLM 生成社区摘要（GraphRAG 自动生成）

### 第四章：C-TWD-KGE 知识图谱表示学习
- [x] WN18RR 公开数据集实验（10 种方法横向对比）
- [x] 编写社区正则化损失函数（L_community）
- [x] 实现三支决策损失（L_TWD，可学习 α/β）
- [x] C-TWD-SimKGC 训练与评估（MRR=0.6125，最优）

### 第五章：跨学科知识关联分析
- [ ] 三元组输入 C-TWD-KGE
- [ ] 挖掘隐式关系
- [ ] 跨学科关联度分析
- [ ] NotebookLM 知识库补充

## 技术栈

| 组件 | 技术 |
|------|------|
| LLM | Qwen3-8B, GLM-4-9B |
| GraphRAG | 1.1.0 (本地) → 2.7.0 (远程) |
| Embedding | BGE-large-zh-v1.5 |
| 向量数据库 | LanceDB |
| 图算法 | Leiden |
| 知识图谱表示 | TransE, C-TWD-KGE |
| 公开数据集 | WN18RR |

## 关键 Prompt 文件

- `prompts/extract_graph.txt` - 三元组抽取
- `prompts/community_report_*.txt` - 社区报告生成
- `prompts/extract_claims.txt` - 声明抽取
- `prompts/global_search_*.txt` - 全局搜索

## 已完成的工作

1. GraphRAG 本地部署文档 (云服务器部署简述.md)
2. 招聘数据采集 (position_extract.csv, 约50条)
3. 政策文本扎根理论编码 (encoding_result.txt)
4. Prompt 模板设计 (5个版本对比)
5. 远程服务器配置 (config/)
