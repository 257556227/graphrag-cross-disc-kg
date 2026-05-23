# Agents.md - AI Agent 操作规范

## 日志记录政策

**所有训练和评估任务必须保存完整日志**，具体要求：

1. **日志保存位置**: `/root/autodl-tmp/graphrag2/ctwd_kge/logs/`
2. **日志命名格式**: `ctwd_kge_YYYYMMDD_HHMMSS.log`
3. **结果文件**: 每次评估后保存 `ctwd_results.json`
4. **更新记录**: 每次有效更改后更新 `Update.md`

### 必须在日志中记录的内容

- 超参数配置 (margin, lambda_community, epochs, lr, etc.)
- 每个 epoch 的 train/val loss
- 最终评估指标 (MRR, Hits@1/3/10)
- 训练时间
- 关键决策和发现

### Update.md 格式

```markdown
## [日期] [实验名称]

### 配置
- 模型:
- 数据集:
- 超参数:

### 结果
| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|-------|-----|--------|--------|---------|

### 结论
- 分析
- 发现
- 待解决
```

## 其他规范

- 所有远程操作使用 SSH 连接到 `root@connect.westc.seetacloud.com:47709`
- Python 环境: `/root/autodl-tmp/conda_envs/test/bin/python`
- 项目路径: `/root/autodl-tmp/graphrag2/ctwd_kge/`
- 远程日志路径: `/root/autodl-tmp/graphrag2/ctwd_kge/logs/`