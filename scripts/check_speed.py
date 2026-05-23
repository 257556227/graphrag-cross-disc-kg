#!/usr/bin/env python3
"""Check training speed"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

def run_command(client, cmd, timeout=60):
    print(f"\n>>> {cmd[:100]}...")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    print(stdout.read().decode('utf-8'))
    err = stderr.read().decode('utf-8')
    if err:
        print(f"STDERR: {err}")

client = ssh_connect()

# 检查最新进度
print("=== 检查最新进度 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC
    tail -5 train_log.txt
""")

# 计算速度
print("\n=== 计算速度 ===")
run_command(client, """
    cd /root/autodl-tmp/graphrag2/third_party/SimKGC

    # 获取当前step和时间
    CURRENT_STEP=$(tail -1 train_log.txt | grep -oP '\\[\\s*\\K[0-9]+(?=/)')
    CURRENT_TIME=$(tail -1 train_log.txt | grep -oP '^\\[\\K[^\\]]+')

    echo "当前step: $CURRENT_STEP"
    echo "当前时间: $CURRENT_TIME"

    # 计算每个epoch的时间
    STEPS_PER_EPOCH=5427
    SECONDS_PER_STEP=$(echo "scale=2; 120 / 20" | bc)  # 20步约2秒
    EPOCH_TIME=$(echo "scale=0; $STEPS_PER_EPOCH * $SECONDS_PER_STEP / 60" | bc)
    TOTAL_TIME=$(echo "scale=0; $EPOCH_TIME * 50 / 60" | bc)

    echo "每步时间: ${SECONDS_PER_STEP}秒"
    echo "每epoch时间: ${EPOCH_TIME}分钟"
    echo "50epoch总时间: ${TOTAL_TIME}小时"
""")

client.close()
