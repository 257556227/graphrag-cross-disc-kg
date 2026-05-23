import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect('connect.westc.seetacloud.com', port=47709, username='root', password='mDokHTk9WBWk', timeout=20, banner_timeout=20)

# Check if bert is available anywhere
stdin, stdout, stderr = client.exec_command("find /root/.cache -name '*bert*' 2>/dev/null | head -5")
print('BERT_IN_CACHE:', stdout.read().decode('utf-8', errors='replace'))

# Check pretrained models dir
stdin, stdout, stderr = client.exec_command('ls /root/autodl-tmp/models/ 2>/dev/null')
print('MODELS_DIR:', stdout.read().decode('utf-8', errors='replace'))

# Check Qwen directory - it is 22G
stdin, stdout, stderr = client.exec_command('du -sh /root/autodl-tmp/Qwen 2>/dev/null; ls /root/autodl-tmp/Qwen/ 2>/dev/null')
print('QWEN:', stdout.read().decode('utf-8', errors='replace'))

# Check if BERT is in transformers cache anywhere
stdin, stdout, stderr = client.exec_command('find /root -name "models--bert-base-uncased" 2>/dev/null | head -3')
print('BERT_MODEL:', stdout.read().decode('utf-8', errors='replace'))

client.close()
print('OK')