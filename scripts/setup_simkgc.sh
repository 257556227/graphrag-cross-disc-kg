#!/bin/bash
set -e

echo "=== Step 1: 备份并删除旧SimKGC目录 ==="
cd /root/autodl-tmp/graphrag2/third_party/
if [ -d "SimKGC" ]; then
    mv SimKGC SimKGC_backup_$(date +%Y%m%d_%H%M%S)
    echo "旧目录已备份"
fi

echo "=== Step 2: Clone新SimKGC代码 ==="
git clone https://github.com/intfloat/SimKGC.git
cd SimKGC
echo "SimKGC代码已clone"

echo "=== Step 3: 检查目录结构 ==="
ls -la

echo "=== Step 4: 检查WN18RR数据 ==="
if [ -d "data/WN18RR" ]; then
    echo "WN18RR数据目录存在"
    ls -la data/WN18RR/
else
    echo "WN18RR数据目录不存在，需要预处理"
fi

echo "=== 完成 ==="
