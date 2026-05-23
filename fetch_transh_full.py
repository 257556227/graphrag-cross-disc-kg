import paramiko
import json
from pathlib import Path

def load_config():
    config_file = Path(__file__).parent / "config" / "servers.json"
    with open(config_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    config = load_config()
    server = config.get("autodl-graphrag")
    host = server["host"]
    port = server["port"]
    user = server["user"]
    password = server["password"]
    remote_path = server["remote_path"]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=password, timeout=30, banner_timeout=30)

    # Get complete transh_train.py
    print("="*60)
    print("COMPLETE TRANSH CODE")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'cat {remote_path}/third_party/transh/transh_train.py')
    code = stdout.read().decode('utf-8', errors='replace')
    print(code)

    # Get data_process.py to understand data format
    print("\n" + "="*60)
    print("DATA PROCESS CODE")
    print("="*60)
    stdin, stdout, stderr = client.exec_command(f'cat {remote_path}/third_party/transh/data_process.py')
    data_code = stdout.read().decode('utf-8', errors='replace')
    print(data_code)

    client.close()
    print("\nDone!")

if __name__ == "__main__":
    main()