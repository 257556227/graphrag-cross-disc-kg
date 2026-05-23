#!/usr/bin/env python3
"""
Probe GPU memory usage for different batch sizes on remote server.
Tests forward + backward pass to determine max feasible batch_size.
"""
import paramiko

SSH_HOST = "connect.westc.seetacloud.com"
SSH_PORT = 47709
SSH_USER = "root"
SSH_PASS = "mDokHTk9WBWk"
PYTHON_PATH = "/root/autodl-tmp/conda_envs/test/bin/python"
SIMKGC_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC"
DATA_DIR = "/root/autodl-tmp/graphrag2/third_party/SimKGC/data/WN18RR"


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS)
    return client


def main():
    client = ssh_connect()

    probe_script = (
        "import sys, os, torch\n"
        "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n"
        "os.environ['HF_HUB_OFFLINE'] = '1'\n"
        f"os.chdir('{SIMKGC_DIR}')\n"
        f"sys.path.insert(0, '{SIMKGC_DIR}')\n"
        f"sys.argv = ['probe', '--task', 'wn18rr', '--model-dir', '/tmp/probe_check',"
        f" '--pretrained-model', 'pretrained_models/bert-base-uncased',"
        f" '--train-path', '{DATA_DIR}/train.txt.json', '--valid-path', '{DATA_DIR}/valid.txt.json']\n"
        "os.makedirs('/tmp/probe_check', exist_ok=True)\n"
        "from config import args\n"
        "from models import build_model\n"
        "from doc import Dataset, collate\n"
        "from dict_hub import build_tokenizer\n"
        "from utils import move_to_cuda, get_model_obj\n"
        "from models import ModelOutput\n"
        "build_tokenizer(args)\n"
        "model = build_model(args).cuda()\n"
        "criterion = torch.nn.CrossEntropyLoss().cuda()\n"
        "optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)\n"
        "train_dataset = Dataset(path=args.train_path, task=args.task)\n"
        "\n"
        "for batch_size in [32, 64, 128, 256]:\n"
        "    try:\n"
        "        torch.cuda.reset_peak_memory_stats()\n"
        "        torch.cuda.empty_cache()\n"
        "        loader = torch.utils.data.DataLoader(\n"
        "            train_dataset, batch_size=batch_size, shuffle=True,\n"
        "            collate_fn=collate, num_workers=0, pin_memory=True, drop_last=True)\n"
        "        batch_dict = next(iter(loader))\n"
        "        batch_dict = move_to_cuda(batch_dict)\n"
        "        outputs = model(**batch_dict)\n"
        "        outputs = get_model_obj(model).compute_logits(output_dict=outputs, batch_dict=batch_dict)\n"
        "        outputs = ModelOutput(**outputs)\n"
        "        logits, labels = outputs.logits, outputs.labels\n"
        "        loss = criterion(logits, labels)\n"
        "        loss += criterion(logits[:, :batch_size].t(), labels)\n"
        "        optimizer.zero_grad()\n"
        "        loss.backward()\n"
        "        optimizer.step()\n"
        "        peak_mem = torch.cuda.max_memory_allocated() / 1024**3\n"
        "        total_mem = torch.cuda.get_device_properties(0).total_mem / 1024**3\n"
        "        print(f'batch_size={batch_size:4d} | Loss={loss.item():.4f} | Peak GPU: {peak_mem:.1f}GB / {total_mem:.1f}GB | OK')\n"
        "        del loss, outputs, logits, labels, batch_dict\n"
        "        torch.cuda.empty_cache()\n"
        "    except RuntimeError as e:\n"
        "        if 'out of memory' in str(e):\n"
        "            print(f'batch_size={batch_size:4d} | OOM!')\n"
        "            torch.cuda.empty_cache()\n"
        "        else:\n"
        "            print(f'batch_size={batch_size:4d} | Error: {e}')\n"
        "    except Exception as e:\n"
        "        print(f'batch_size={batch_size:4d} | Error: {e}')\n"
    )

    sftp = client.open_sftp()
    with sftp.open(f'{SIMKGC_DIR}/probe_batch_size.py', 'w') as f:
        f.write(probe_script)
    sftp.close()
    print("Uploaded probe script")

    stdin, stdout, stderr = client.exec_command(
        f"cd {SIMKGC_DIR} && {PYTHON_PATH} probe_batch_size.py", timeout=300)
    out = stdout.read().decode('utf-8')
    err = stderr.read().decode('utf-8')
    print("\n=== Probe Results ===")
    print(out)
    if err:
        print(f"STDERR (last 500): {err[-500:]}")

    client.close()


if __name__ == '__main__':
    main()
