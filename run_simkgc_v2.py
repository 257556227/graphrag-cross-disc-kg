#!/usr/bin/env python3
"""Run SimKGC community with proper process management."""
import paramiko, time, base64, os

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

print("Step 1: Killing old processes and cleaning GPU memory...")
out, err = ssh_cmd("killall -9 python 2>/dev/null; sleep 3; nvidia-smi 2>/dev/null | head -10", timeout=30)
print(out)

print("\nStep 2: Uploading train_simkgc_community.py...")
with open('train_simkgc_community.py', 'r') as f:
    script_content = f.read()

encoded = base64.b64encode(script_content.encode()).decode()
out, err = ssh_cmd(f"echo {encoded} | base64 -d > {PROJECT}/scripts/train_simkgc_community.py", timeout=30)
print(f"Upload: {err.strip() or 'OK'}")

# Create a standalone runner script
runner_script = '''#!/usr/bin/env python
import os, sys, torch, json, time, logging
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community_{ts}.log'

logging.basicConfig(level=logging.INFO,
                   format='%(asctime)s %(message)s',
                   handlers=[logging.FileHandler(log_file, mode='w'),
                             logging.StreamHandler(sys.stdout)])
logger = logging.getLogger()

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge/scripts')
from train_simkgc_community import main

logger.info("Starting SimKGC with Community-Aware Negative Sampling")
try:
    final_metrics = main()
    logger.info(f"Training completed: {final_metrics}")

    results_path = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt'
    with open(results_path, 'w') as f:
        f.write("SimKGC Community Results\\n")
        f.write("="*50 + "\\n")
        f.write(f"MRR: {final_metrics['MRR']:.6f}\\n")
        f.write(f"Hits@1: {final_metrics['Hits@1']:.6f}\\n")
        f.write(f"Hits@10: {final_metrics['Hits@10']:.6f}\\n")
    logger.info(f"Results saved to {results_path}")
    print("RESULTS_JSON:" + json.dumps({"status": "success", **final_metrics}))
except Exception as e:
    logger.error(f"Error: {e}")
    import traceback
    logger.error(traceback.format_exc())
    print("RESULTS_JSON:" + json.dumps({"status": "error", "error": str(e)}))
'''

encoded_runner = base64.b64encode(runner_script.encode()).decode()
out, err = ssh_cmd(f"echo {encoded_runner} | base64 -d > {PROJECT}/scripts/run_simkgc_simple.py", timeout=30)
print(f"Runner script: {err.strip() or 'OK'}")

print("\nStep 3: Running training (this will take ~20-25 minutes)...")
# Use nohup and redirect to log file for reliable execution
out, err = ssh_cmd(
    f"cd {PROJECT} && nohup {PYTHON} scripts/run_simkgc_simple.py > /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_run_out.log 2>&1 &",
    timeout=30
)
print(f"Started: {out.strip()}")
print("Waiting 5 seconds for process to start...")
time.sleep(5)

# Check if process started
out, err = ssh_cmd("ps aux | grep run_simkgc_simple | grep -v grep", timeout=10)
print(f"Process check: {out.strip() or 'Not running yet'}")

# Wait for a while then check logs
print("\nWaiting 2 minutes for BERT initialization...")
time.sleep(120)

# Check log file
out, err = ssh_cmd("ls -lt /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community*.log 2>/dev/null | head -3", timeout=10)
print(f"\nRecent log files:\n{out}")

# Get latest log content
out, err = ssh_cmd("cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community_*.log 2>/dev/null | tail -50", timeout=10)
print(f"\nLatest log:\n{out if out else '(empty)'}")

print("\n" + "="*60)
print("NOTE: The training is running in background.")
print("Check results later with: cat results_simkgc_community.txt")
print("="*60)