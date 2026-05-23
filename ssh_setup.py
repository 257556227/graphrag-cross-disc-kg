import paramiko
import sys

host = 'connect.westc.seetacloud.com'
port = 47709
user = 'root'
password = 'mDokHTk9WBWk'

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

try:
    client.connect(host, port=port, username=user, password=password, timeout=30)
    print("Connected successfully!")

    # Create base directory structure
    commands = [
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/config",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/data",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/models",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/training",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/evaluation",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/utils",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/scripts",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/tests",
        "mkdir -p /root/autodl-tmp/graphrag2/ctwd_kge/configs",
    ]

    for cmd in commands:
        stdin, stdout, stderr = client.exec_command(cmd)
        exit_status = stdout.channel.recv_exit_status()
        if exit_status != 0:
            print(f"Error running: {cmd}")
            print(stderr.read().decode())
        else:
            print(f"Ran: {cmd}")

    # List created structure
    stdin, stdout, stderr = client.exec_command("ls -la /root/autodl-tmp/graphrag2/ctwd_kge/")
    print(stdout.read().decode())

    client.close()
    print("Done!")
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)