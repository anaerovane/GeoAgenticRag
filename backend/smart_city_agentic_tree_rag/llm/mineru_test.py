"""Test MinerU full extraction flow."""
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
print(f"  Upload URL: {upload_url[:80]}...", flush=True)

# Step 2: Upload file
print("Step 2: Uploading file (8.2MB)...", flush=True)
pdf_path = '/home/wuzheng/IOC/ICDM/mst-rag/data/uploads/2025.emnlp-industry.15.pdf'
with open(pdf_path, 'rb') as f:
    upload_res = requests.put(upload_url, data=f, timeout=120)
print(f"  Upload status: {upload_res.status_code}", flush=True)
if upload_res.status_code != 200:
    print(f"  Upload body: {upload_res.text}", flush=True)
    sys.exit(1)

# Step 3: Poll results
print("Step 3: Polling results (up to 5 min)...", flush=True)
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
            print(f"  Downloading result...", flush=True)
            zip_res = requests.get(zip_url, timeout=60)
            with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
                names = zf.namelist()
                print(f"  ZIP contents: {names[:10]}", flush=True)
                for name in names:
                    if name.endswith('.md'):
                        md = zf.read(name).decode('utf-8')
                        print(f"\n=== SUCCESS! Markdown length: {len(md)} ===", flush=True)
                        print(md[:1000], flush=True)
                        sys.exit(0)
        elif state == 'failed':
            print(f"  FAILED: {item.get('err_msg')}", flush=True)
            sys.sleep(10)

print("TIMEOUT after 5 minutes", flush=True)

