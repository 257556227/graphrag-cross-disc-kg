#!/usr/bin/env python3
"""Run SimKGC community - direct run."""
import paramiko, time, base64

HOST = 'connect.westc.seetacloud.com'
PORT = 47709
USER = 'root'
PASS = 'mDokHTk9WBWk'
PROJECT = '/root/autodl-tmp/graphrag2/ctwd_kge'
PYTHON = '/root/autodl-tmp/conda_envs/test/bin/python'

def ssh_cmd(cmd, timeout=30):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    time.sleep(3)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

# Kill old processes
print("Cleaning up...")
ssh_cmd("killall -9 python 2>/dev/null; sleep 2; echo done", timeout=15)

# Upload script
print("Uploading...")
with open('train_simkgc_community.py', 'r') as f:
    encoded = base64.b64encode(f.read().encode()).decode()
ssh_cmd(f"echo {encoded} | base64 -d > {PROJECT}/scripts/train_simkgc_community.py", timeout=30)

# Create runner with explicit output
runner = '''#!/root/autodl-tmp/conda_envs/test/bin/python
import os, sys, torch, json, time, logging
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Create explicit log file
ts = time.strftime('%Y%m%d_%H%M%S')
log_path = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_{ts}.log'

# Set up logging to both file and stderr
logger = logging.getLogger()
logger.setLevel(logging.INFO)
fh = logging.FileHandler(log_path)
fh.setLevel(logging.INFO)
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
logger.addHandler(fh)
logger.addHandler(ch)

logger.info("Script starting")
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge/scripts')
logger.info(f"Python: {sys.executable}")
logger.info(f"CWD: {os.getcwd()}")

try:
    from train_simkgc_community import main as run_main
    logger.info("Calling main()...")
    m = run_main()
    logger.info(f"Done: {m}")
    with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt','w') as f:
        f.write(f"MRR={m['MRR']:.6f}\\n")
        f.write(f"Hits@1={m['Hits@1']:.6f}\\n")
        f.write(f"Hits@10={m['Hits@10']:.6f}\\n")
except Exception as e:
    logger.error(f"Error: {e}")
    import traceback
    logger.error(traceback.format_exc())
'''
encoded_runner = base64.b64encode(runner.encode()).decode()
ssh_cmd(f"echo {encoded_runner} | base64 -d > {PROJECT}/scripts/run_simkgc.py", timeout=30)

# Run directly and wait for output (with timeout)
print("Running SimKGC (this takes ~20-25 minutes)...")
print("="*60)

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
stdin, stdout, stderr = client.exec_command(f"cd {PROJECT} && {PYTHON} scripts/run_simkgc.py 2>&1", timeout=1200)
# Read output with timeout
output = ""
while True:
    try:
        line = stdout.readline()
        if not line:
            break
        output += line
        print(line.strip())  # Stream output
    except Exception:
        break
client.close()

print("="*60)
print("\nChecking results file...")
out, err = ssh_cmd("cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt 2>/dev/null || echo 'No results file'", timeout=10)
print(out if out else "(not found)")