#!/usr/bin/env python3
"""Upload and run SimKGC with Community-Aware Negative Sampling on remote GPU server."""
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
    time.sleep(2)
    out = stdout.read().decode()
    err = stderr.read().decode()
    client.close()
    return out, err

print("Killing old processes...")
ssh_cmd("killall -9 python 2>/dev/null; sleep 1; echo done", timeout=10)

# Read local script
with open('train_simkgc_community.py', 'r') as f:
    script_content = f.read()

# Encode to base64 for safe传输
encoded = base64.b64encode(script_content.encode()).decode()

# Upload to remote
print("\nUploading train_simkgc_community.py...")
cmd = f"echo {encoded} | base64 -d > {PROJECT}/scripts/train_simkgc_community.py"
out, err = ssh_cmd(cmd, timeout=30)
if err.strip():
    print(f"Upload stderr: {err}")

# Verify upload
out, err = ssh_cmd(f"ls -la {PROJECT}/scripts/train_simkgc_community.py", timeout=10)
print(f"Uploaded file: {out.strip()}")

# Run the training
print("\n" + "=" * 60)
print("Running SimKGC with Community-Aware Negative Sampling")
print("=" * 60)

script = '''#!/root/autodl-tmp/conda_envs/test/bin/python
import os, sys, torch, json, time, logging
from pathlib import Path

sys.path.insert(0, '/root/autodl-tmp/graphrag2/ctwd_kge')

# Set offline mode for transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ts = time.strftime('%Y%m%d_%H%M%S')
log_file = f'/root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community_{ts}.log'
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                    handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
logger = logging.getLogger('simkgc_community')

from train_simkgc_community import main

logger.info("="*60)
logger.info("SimKGC with Community-Aware Negative Sampling")
logger.info("="*60)

try:
    final_metrics = main()
    logger.info("Training completed successfully")
    logger.info(f"Final metrics: {final_metrics}")

    # Write results to file
    results_path = '/root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt'
    with open(results_path, 'w') as f:
        f.write("SimKGC with Community-Aware Negative Sampling Results\\n")
        f.write("="*60 + "\\n")
        f.write(f"MRR: {final_metrics['MRR']:.6f}\\n")
        f.write(f"Hits@1: {final_metrics['Hits@1']:.6f}\\n")
        f.write(f"Hits@10: {final_metrics['Hits@10']:.6f}\\n")
        f.write("\\nConfiguration:\\n")
        f.write("- 50% negative samples from same community\\n")
        f.write("- 50% random corruption\\n")
        f.write("- Only modify negative sampling logic\\n")
    logger.info(f"Results written to {results_path}")
    print("RESULTS_JSON:" + json.dumps({"status": "success", **final_metrics}))

except Exception as e:
    logger.error(f"Error during training: {{e}}")
    import traceback
    logger.error(traceback.format_exc())
    print("RESULTS_JSON:" + json.dumps({"status": "error", "error": str(e)}))
'''

encoded_script = base64.b64encode(script.encode()).decode()
ssh_cmd(f"echo {encoded_script} | base64 -d > {PROJECT}/scripts/run_simkgc_community.py", timeout=30)

print("\nStarting training (~25 min expected)...")
out, err = ssh_cmd(f"cd {PROJECT} && {PYTHON} scripts/run_simkgc_community.py 2>&1", timeout=1800)
print(out)

# Show results
cmd = f"cat /root/autodl-tmp/graphrag2/ctwd_kge/logs/results_simkgc_community.txt 2>/dev/null || echo 'Results file not found'"
out, err = ssh_cmd(cmd, timeout=10)
print(f"\n{'='*60}")
print("SimKGC Community Results:")
print(out)
print(f"{'='*60}")

# Show log
cmd = f"tail -50 /root/autodl-tmp/graphrag2/ctwd_kge/logs/simkgc_community_*.log 2>/dev/null | head -100"
out, err = ssh_cmd(cmd, timeout=10)
if out.strip():
    print("\nRecent log output:")
    print(out)