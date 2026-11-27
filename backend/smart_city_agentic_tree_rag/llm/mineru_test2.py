"""Test MinerU - read file to memory first."""
import requests
import json
import time
import io
import zipfile
import sys
import os

token = os.environ["MINERU_API_KEY"]
headers = {
    'Content-Type': 'application/json',
    'Authorization': f'Bearer {token}'
}

# Step 1: Get upload URL
print("Step 1: Getting upload URL...", flush=True)
url = 'https://mineru.net/api/v4/file-urls/batch'
data = {
    'files': [{'name': '2025.emnlp-industry.15.pdf'}],
    'model_version': 'pipeline'
}
res = requests.post(url, headers=headers, json=data, timeout=30)
result = res.json()
print(f"  Code: {result['code']}, batch_id: {result['data']['batch_id']}", flush=True)
batch_id = result['data']['batch_id']
upload_url = result['data']['file_urls'][0]

# Step 2: Upload file (read to memory first)
print("Step 2: Reading file to memory...", flush=True)
pdf_path = '/home/wuzheng/IOC/ICDM/mst-rag/data/uploads/2025.emnlp-industry.15.pdf'
with open(pdf_path, 'rb') as f:
    file_data = f.read()
print(f"  File size: {len(file_data)} bytes", flush=True)
print("Step 3: Uploading...", flush=True)
upload_res = requests.put(upload_url, data=file_data, timeout=120)
print(f"  Upload status: {upload_res.status_code}", flush=True)

# Step 3: Poll results
print("Step 4: Polling results...", flush=True)
poll_url = f'https://mineru.net/api/v4/extract-results/batch/{batch_id}'
start = time.time()
while time.time() - start < 300:
    res = requests.get(poll_url, headers=headers, timeout=30)
    result = res.json()
    items = result['data'].get('extract_result', [])
    for item in items:
        state = item.get('state')
        elapsed = int(time.time() - start)
        print(f"  [{elapsed}s] State: {state}", flush=True)
        if state == 'done':
            zip_url = item['full_zip_url']
            print(f"  Downloading...", flush=True)
            zip_res = requests.get(zip_url, timeout=60)
            with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
                for name in zf.namelist():
                    if name.endswith('.md'):
                        md = zf.read(name).decode('utf-8')
                        print(f"\n=== SUCCESS! Markdown: {len(md)} chars ===", flush=True)
                        print(md[:800], flush=True)
                        sys.exit(0)
        elif state == 'failed':
            print(f"  FAILED: {item.get('err_msg')}", flush=True)
            sys.exit(1)
    time.sleep(10)

print("TIMEOUT", flush=True)

