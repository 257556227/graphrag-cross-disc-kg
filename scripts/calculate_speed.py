#!/usr/bin/env python3
"""Calculate training speed"""
import paramiko
import re
from datetime import datetime

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"

def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client

client = ssh_connect()

# 获取最近的日志
stdin, stdout, stderr = client.exec_command(
    "cd /root/autodl-tmp/graphrag2/third_party/SimKGC && tail -100 train_log.txt",
    timeout=60
)
logs = stdout.read().decode('utf-8')

# 解析日志
pattern = r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)\].*Epoch: \[(\d+)\]\[(\d+)/(\d+)\]'
matches = re.findall(pattern, logs)

if len(matches) >= 2:
    first_time = datetime.strptime(matches[0][0], '%Y-%m-%d %H:%M:%S,%f')
    last_time = datetime.strptime(matches[-1][0], '%Y-%m-%d %H:%M:%S,%f')
    first_step = int(matches[0][2])
    last_step = int(matches[-1][2])

    time_diff = (last_time - first_time).total_seconds()
    step_diff = last_step - first_step

    seconds_per_step = time_diff / step_diff if step_diff > 0 else 0
    steps_per_epoch = int(matches[0][3])
    epoch_time_minutes = (steps_per_epoch * seconds_per_step) / 60
    total_hours = (epoch_time_minutes * 50) / 60

    print(f"当前进度: Epoch {matches[-1][1]}, Step {last_step}/{steps_per_epoch}")
    print(f"每步时间: {seconds_per_step:.2f}秒")
    print(f"每epoch时间: {epoch_time_minutes:.1f}分钟")
    print(f"50epoch总时间: {total_hours:.1f}小时")
else:
    print("无法解析日志")

client.close()
