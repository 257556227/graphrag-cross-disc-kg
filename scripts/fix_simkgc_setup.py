#!/usr/bin/env python3
"""Fix SimKGC setup - use Chinese mirror and check preprocessing"""
import paramiko
import time

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

def run_command(client, cmd, timeout=600):
    print(f"\n>>> 执行: {cmd[:100]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)

    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            print(stdout.channel.recv(1024).decode('utf-8'), end='')
        time.sleep(0.1)

    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

    return stdout.channel.exit_status

def main():
    print("=== 修复SimKGC设置 ===")

    client = ssh_connect()

    try:
        # Step 1: 检查旧备份是否有BERT模型
        print("\n=== Step 1: 检查旧备份的BERT模型 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/

            # 查找旧备份
            BACKUP_DIR=$(ls -d SimKGC_backup_* 2>/dev/null | head -1)
            if [ -n "$BACKUP_DIR" ]; then
                echo "找到旧备份: $BACKUP_DIR"
                if [ -d "$BACKUP_DIR/pretrained_models" ]; then
                    echo "旧备份有pretrained_models目录"
                    ls -la "$BACKUP_DIR/pretrained_models/"
                else
                    echo "旧备份没有pretrained_models目录"
                fi
            else
                echo "没有找到旧备份"
            fi
        """)

        # Step 2: 从旧备份复制BERT模型
        print("\n=== Step 2: 从旧备份复制BERT模型 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/

            BACKUP_DIR=$(ls -d SimKGC_backup_* 2>/dev/null | head -1)
            if [ -n "$BACKUP_DIR" ] && [ -d "$BACKUP_DIR/pretrained_models" ]; then
                echo "从旧备份复制BERT模型..."
                cp -r "$BACKUP_DIR/pretrained_models" SimKGC/
                echo "复制完成"
                ls -la SimKGC/pretrained_models/
            else
                echo "旧备份没有BERT模型，需要使用镜像下载"
            fi
        """)

        # Step 3: 如果没有，使用镜像下载
        print("\n=== Step 3: 使用镜像下载BERT（如果需要）===")
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            if [ ! -d "pretrained_models/bert-base-uncased" ]; then
                echo "使用HF镜像下载bert-base-uncased..."

                # 设置镜像
                export HF_ENDPOINT=https://hf-mirror.com

                {PYTHON_PATH} -c "
from huggingface_hub import snapshot_download
import os

model_dir = 'pretrained_models/bert-base-uncased'
print('下载bert-base-uncased...')
snapshot_download(
    repo_id='bert-base-uncased',
    local_dir=model_dir,
    local_dir_use_symlinks=False
)
print('下载完成')
"
            else
                echo "BERT模型已存在"
            fi

            echo "检查模型文件:"
            ls -la pretrained_models/bert-base-uncased/
        """, timeout=1800)

        # Step 4: 检查预处理需要的文件
        print("\n=== Step 4: 检查预处理需要的文件 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            echo "检查WN18RR原始数据:"
            ls -la data/WN18RR/

            echo ""
            echo "检查preprocess.py需要的文件:"
            grep -E "assert|os.path.exists" preprocess.py | head -20
        """)

        # Step 5: 从旧备份复制预处理文件
        print("\n=== Step 5: 从旧备份复制预处理文件 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/

            BACKUP_DIR=$(ls -d SimKGC_backup_* 2>/dev/null | head -1)
            if [ -n "$BACKUP_DIR" ] && [ -d "$BACKUP_DIR/data/WN18RR" ]; then
                echo "检查旧备份的WN18RR数据:"
                ls -la "$BACKUP_DIR/data/WN18RR/"

                # 检查是否有JSON文件
                if ls "$BACKUP_DIR/data/WN18RR/"*.json 1> /dev/null 2>&1; then
                    echo "旧备份有预处理JSON文件，复制..."
                    cp "$BACKUP_DIR/data/WN18RR/"*.json SimKGC/data/WN18RR/
                    echo "复制完成"
                else
                    echo "旧备份没有JSON文件"
                fi
            fi

            echo "当前WN18RR数据:"
            ls -la SimKGC/data/WN18RR/
        """)

        # Step 6: 检查wordnet-mlj12-definitions.txt
        print("\n=== Step 6: 检查definitions文件 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            if [ -f "data/WN18RR/wordnet-mlj12-definitions.txt" ]; then
                echo "definitions文件存在"
                wc -l data/WN18RR/wordnet-mlj12-definitions.txt
                head -5 data/WN18RR/wordnet-mlj12-definitions.txt
            else
                echo "definitions文件不存在，从旧备份复制"
                cp /root/autodl-tmp/graphrag2/third_party/SimKGC_backup_*/data/WN18RR/wordnet-mlj12-definitions.txt data/WN18RR/ 2>/dev/null || echo "复制失败"
            fi
        """)

        print("\n=== 修复完成 ===")

    finally:
        client.close()

if __name__ == "__main__":
    main()
