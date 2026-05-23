#!/usr/bin/env python3
"""Fixed SimKGC setup script with correct Python path"""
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
    """执行远程命令并打印输出"""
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
    print("=== 开始SimKGC环境准备（修复版）===")

    client = ssh_connect()

    try:
        # Step 1: 检查Python环境
        print("\n=== Step 1: 检查Python环境 ===")
        run_command(client, f"""
            echo "Python路径: {PYTHON_PATH}"
            {PYTHON_PATH} --version
            {PYTHON_PATH} -m pip list | grep -E "torch|transformers|tokenizers"
        """)

        # Step 2: 下载bert-base-uncased
        print("\n=== Step 2: 下载bert-base-uncased模型 ===")
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 安装huggingface_hub
            {PYTHON_PATH} -m pip install huggingface_hub -q

            # 下载模型
            {PYTHON_PATH} -c "
from huggingface_hub import snapshot_download
import os

model_dir = 'pretrained_models/bert-base-uncased'
if not os.path.exists(model_dir):
    print('下载bert-base-uncased...')
    snapshot_download(
        repo_id='bert-base-uncased',
        local_dir=model_dir,
        local_dir_use_symlinks=False
    )
    print('下载完成')
else:
    print('模型已存在')
"

            echo "检查模型文件:"
            ls -la pretrained_models/bert-base-uncased/
        """, timeout=1800)  # 30分钟超时

        # Step 3: 运行预处理
        print("\n=== Step 3: 运行WN18RR预处理 ===")
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            # 检查是否已有预处理文件
            if ls data/WN18RR/*.json 1> /dev/null 2>&1; then
                echo "预处理文件已存在，跳过"
            else
                echo "运行预处理..."
                {PYTHON_PATH} preprocess.py --task wn18rr
                echo "预处理完成"
            fi

            echo "检查预处理文件:"
            ls -la data/WN18RR/*.json
        """, timeout=600)

        # Step 4: 验证环境
        print("\n=== Step 4: 验证环境 ===")
        run_command(client, f"""
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC

            echo "检查GPU:"
            {PYTHON_PATH} -c "import torch; print(f'CUDA: {{torch.cuda.is_available()}}'); print(f'GPU: {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}}')"
        """)

        print("\n=== 环境准备完成 ===")

    finally:
        client.close()

if __name__ == "__main__":
    main()
