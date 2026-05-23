#!/usr/bin/env python3
"""Run SimKGC community - simplified version."""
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

# Create runner
runner = '''#!/root/autodl-tmp/conda_envs/test/bin/python
import os, sys, torch, json, time, logging
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler()])
logger = logging.getLogger()
ts = time.strftime('%Y%m%d_%H%M%S')
fh = logging.FileHandler(f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_{ts}.log')
fh.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
logger.addHandler(fh)
logger.info("Starting")
sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge/scripts')
try:
    from train_simkgc_community import main as run_main
    m = run_main()
    logger.info(f"Done: {m}")
    with open('/root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt','w') as f:
        f.write(f"MRR={m['MRR']:.6f}\\n")
except Exception as e:
    logger.error(f"Error: {e}")
    import traceback
    logger.error(traceback.format_exc())
'''
encoded_runner = base64.b64encode(runner.encode()).decode()
ssh_cmd(f"echo {encoded_runner} | base64 -d > {PROJECT}/scripts/run_simkgc.py", timeout=30)

# Launch with nohup - use shell=True to handle the background properly
print("Launching training...")
client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
channel = client.get_transport().open_session()
channel.exec_command(f"cd {PROJECT} && {PYTHON} scripts/run_simkgc.py > /tmp/simkgc_out.log 2>&1 &")
# Don't read output - just close
time.sleep(1)
channel.close()
client.close()
print("Training launched in background.")

# Wait 3 minutes and check progress
print("\nWaiting 3 minutes for BERT encoding...")
time.sleep(180)

# Check status
print("\nChecking status...")
out, err = ssh_cmd("tail -20 /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_*.log 2>/dev/null | tail -30", timeout=10)
print(f"Log tail:\n{out if out else '(no log yet)'}")

out, err = ssh_cmd("ps aux | grep run_simkgc | grep -v grep", timeout=10)
print(f"Process: {out if out else '(not running)'}")