"""MinerU API client for PDF/Document extraction.

MinerU API v4 - batch file upload flow:
1. Get upload URL via POST /api/v4/file-urls/batch
2. Upload file via PUT {file_url} (uses curl for large files to avoid timeout)
3. Poll results via GET /api/v4/extract-results/batch/{batch_id}
4. Download result ZIP and extract markdown (verify=False for CDN cert issue)
"""
from __future__ import annotations
import io
import os
import json
import logging
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import requests as _requests
from requests.packages.urllib3.exceptions import InsecureRequestWarning

# Suppress SSL warnings for CDN (cert expired on cdn-mineru.openxlab.org.cn)
_requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

logger = logging.getLogger(__name__)

# MinerU API v4 endpoints
BASE_URL = "https://mineru.net/api/v4"
BATCH_URL = f"{BASE_URL}/file-urls/batch"
BATCH_RESULTS_URL = f"{BASE_URL}/extract-results/batch"


@dataclass
class MinerUResult:
    """Parsed result from MinerU extraction."""
    markdown: str
    task_id: str
    batch_id: str
    images: List[bytes]
    raw_zip: bytes


class MinerUClient:
    """
    MinerU API v4 client using batch file upload.

    Note: All API calls require elevated network permissions (WinError 10013).
    """

    def __init__(self, api_key: str, poll_interval: int = 10, max_wait: int = 300):
        self.api_key = api_key
        self.poll_interval = poll_interval
        self.max_wait = max_wait

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def extract_file(self, file_path: Path, model_version: str = "vlm") -> MinerUResult:
        """
        Extract a local file using MinerU API v4 (batch file upload flow).

        Args:
            file_path: Path to local file
            model_version: "pipeline", "vlm", or "MinerU-HTML"

        Returns:
            MinerUResult with markdown and images
        """
        file_path = Path(file_path)

        # Step 1: Get upload URL
        logger.info(f"MinerU: Getting upload URL for {file_path.name}")
        data = {
            "files": [{"name": file_path.name}],
            "model_version": model_version,
        }
        res = _requests.post(BATCH_URL, headers=self._headers(), json=data, timeout=30)
        res.raise_for_status()
        result = res.json()

        if result.get("code") != 0:
            raise RuntimeError(f"MinerU API error: {result.get('msg')}")

        batch_id = result["data"]["batch_id"]
        file_urls = result["data"]["file_urls"]
        logger.info(f"MinerU: Got batch_id={batch_id}")

        # Step 2: Upload file via curl (more reliable for large files / slow connections)
        logger.info(f"MinerU: Uploading {file_path.name} via curl")
        upload_url = file_urls[0]
        curl_cmd = [
            "curl", "-s", "-X", "PUT",
            "-T", str(file_path),
            "--max-time", "600",
            upload_url
        ]
        proc = subprocess.run(curl_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Upload failed (curl): {proc.stderr}")
        logger.info("MinerU: Upload complete")

        # Step 3: Poll for results
        return self._poll_results(batch_id)

    def _poll_results(self, batch_id: str) -> MinerUResult:
        """Poll batch results until all tasks complete."""
        url = f"{BATCH_RESULTS_URL}/{batch_id}"
        start_time = time.time()

        while time.time() - start_time < self.max_wait:
            res = _requests.get(url, headers=self._headers(), timeout=30)
            res.raise_for_status()
            result = res.json()

            if result.get("code") != 0:
                raise RuntimeError(f"MinerU poll error: {result.get('msg')}")

            extract_results = result["data"].get("extract_result", [])
            all_done = True
            any_done = False

            for item in extract_results:
                state = item.get("state")
                name = item.get("file_name")

                if state == "done":
                    any_done = True
                    logger.info(f"MinerU: {name} -> done")
                elif state == "failed":
                    logger.error(f"MinerU: {name} failed: {item.get('err_msg')}")
                else:
                    all_done = False
                    logger.info(f"MinerU: {name} -> {state}")

            if all_done and any_done:
                # Download results
                for item in extract_results:
                    if item.get("state") == "done":
                        return self._download_result(item)

            time.sleep(self.poll_interval)

        raise TimeoutError(f"MinerU extraction timed out after {self.max_wait}s")

    def _download_result(self, item: Dict) -> MinerUResult:
        """Download and parse result ZIP."""
        zip_url = item["full_zip_url"]
        logger.info(f"MinerU: Downloading result from {zip_url[:80]}...")

        res = _requests.get(zip_url, timeout=120, verify=False)
        res.raise_for_status()

        markdown = ""
        images = []

        with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
            for name in zf.namelist():
                if name.endswith(".md"):
                    markdown = zf.read(name).decode("utf-8")
                elif name.startswith("images/"):
                    images.append(zf.read(name))

        return MinerUResult(
            markdown=markdown,
            task_id=item.get("data_id", ""),
            batch_id="",
            images=images,
            raw_zip=res.content,
        )


def get_mineru_client() -> MinerUClient:
    """Get MinerU client using API key from environment."""
    return MinerUClient(api_key=os.getenv("MINERU_API_KEY", ""))

