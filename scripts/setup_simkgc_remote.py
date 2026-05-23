#!/usr/bin/env python3
"""Remote SimKGC setup script using paramiko"""
import paramiko
import time

# SSH配置
SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"  # 从config/servers.json读取

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

def run_command(client, cmd, timeout=300):
    """执行远程命令并打印输出"""
    print(f"\n>>> 执行: {cmd}")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)

    # 实时打印输出
    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            print(stdout.channel.recv(1024).decode('utf-8'), end='')
        time.sleep(0.1)

    # 读取剩余输出
    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

    return stdout.channel.exit_status

def main():
    print("=== 开始SimKGC环境准备 ===")

    client = ssh_connect()

    try:
        # Step 1: 备份旧目录
        print("\n=== Step 1: 备份旧SimKGC目录 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/
            if [ -d "SimKGC" ]; then
                BACKUP_NAME="SimKGC_backup_$(date +%Y%m%d_%H%M%S)"
                mv SimKGC "$BACKUP_NAME"
                echo "旧目录已备份为: $BACKUP_NAME"
            else
                echo "SimKGC目录不存在，跳过备份"
            fi
        """)

        # Step 2: Clone新代码
        print("\n=== Step 2: Clone新SimKGC代码 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/
            git clone https://github.com/intfloat/SimKGC.git
            echo "Clone完成"
        """, timeout=600)

        # Step 3: 检查目录结构
        print("\n=== Step 3: 检查目录结构 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC
            ls -la
        """)

        # Step 4: 检查WN18RR数据
        print("\n=== Step 4: 检查WN18RR数据 ===")
        run_command(client, """
            cd /root/autodl-tmp/graphrag2/third_party/SimKGC
            if [ -d "data/WN18RR" ]; then
                echo "WN18RR数据目录存在"
                ls -la data/WN18RR/
                echo ""
                echo "检查预处理文件:"
                ls -la data/WN18RR/*.json 2>/dev/null || echo "无JSON文件"
            else
                echo "WN18RR数据目录不存在"
            fi
        """)

        # Step 5: 检查GPU和磁盘空间
        print("\n=== Step 5: 检查GPU和磁盘空间 ===")
        run_command(client, """
            echo "GPU信息:"
            nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
            echo ""
            echo "磁盘空间:"
            df -h /root/autodl-tmp/
        """)

        print("\n=== 环境准备完成 ===")

    finally:
        client.close()

if __name__ == "__main__":
    main()
