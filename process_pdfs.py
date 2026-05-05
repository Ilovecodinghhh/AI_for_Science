import os
import requests
import time
import json

API_BASE = "https://mineru.net/api/v4"
TOKEN = "eyJ0eXBlIjoiSldUIiwiYWxnIjoiSFM1MTIifQ.eyJqdGkiOiI3NDQwMDYwMSIsInJvbCI6IlJPTEVfUkVHSVNURVIiLCJpc3MiOiJPcGVuWExhYiIsImlhdCI6MTc3Nzk5MjM5MSwiY2xpZW50SWQiOiJsa3pkeDU3bnZ5MjJqa3BxOXgydyIsInBob25lIjoiIiwib3BlbklkIjpudWxsLCJ1dWlkIjoiYjgyZDhkZmMtMmI4MC00YWU2LThmMjgtODYxY2I4Nzk3NWMwIiwiZW1haWwiOiIiLCJleHAiOjE3ODU3NjgzOTF9.6V8mgkFYSL3ETKFsR_Cql5KRD_8p2hC0tsja5VyUZl_zjvqKIlDfeZtFtRc-TDcINw-woS3Day39C_Tappii6g"

HEADERS = {"Authorization": f"Bearer {TOKEN}"}

PDF_DIR = "/home/openclaw612/.openclaw/workspace/AI_for_Science"
OUTPUT_DIR = os.path.join(PDF_DIR, "markdown_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

pdfs = [f for f in os.listdir(PDF_DIR) if f.endswith('.pdf')]
print(f"Found {len(pdfs)} PDFs to process\n")

# Get upload URLs
print("Step 1: Getting upload URLs...")
files_payload = [{"name": pdf, "is_ocr": False} for pdf in pdfs]
r = requests.post(f"{API_BASE}/file-urls/batch",
    headers={**HEADERS, "Content-Type": "application/json"},
    json={"enable_formula": True, "language": "en", "layout_model": "doclayout_yolo",
          "enable_table": True, "files": files_payload})
data = r.json()
batch_id = data["data"]["batch_id"]
upload_urls = data["data"]["file_urls"]
print(f"Batch ID: {batch_id}")

# Upload each PDF (no Content-Type for OSS pre-signed)
print("\nStep 2: Uploading PDFs...")
for i, (pdf, url) in enumerate(zip(pdfs, upload_urls)):
    filepath = os.path.join(PDF_DIR, pdf)
    with open(filepath, 'rb') as f:
        r = requests.put(url, data=f.read())
    status = "✓" if r.status_code == 200 else f"✗ ({r.status_code})"
    print(f"  [{i+1}/{len(pdfs)}] {status} {pdf[:70]}")

# Start batch processing
print("\nStep 3: Starting batch processing...")
r = requests.post(f"{API_BASE}/extract/batch/{batch_id}", headers=HEADERS)
print(f"Start response: status={r.status_code}, body={r.text[:200]}")

# Poll for completion
print("\nStep 4: Waiting for processing...")
max_wait = 600
waited = 0
while waited < max_wait:
    time.sleep(20)
    waited += 20
    r = requests.get(f"{API_BASE}/extract/batch/{batch_id}", headers=HEADERS)
    status_data = r.json()
    
    if status_data.get("code") != 0:
        print(f"  Error: {status_data}")
        break
    
    extract_result = status_data.get("data", {}).get("extract_result", [])
    done = sum(1 for x in extract_result if x.get("state") == "done")
    failed = sum(1 for x in extract_result if x.get("state") == "failed")
    total = len(extract_result)
    
    print(f"  [{waited}s] {done}/{total} done, {failed} failed")
    
    if total > 0 and done + failed >= total:
        break
else:
    print("  Timeout!")

# Download results
print("\nStep 5: Downloading markdown results...")
r = requests.get(f"{API_BASE}/extract/batch/{batch_id}", headers=HEADERS)
final_status = r.json()

for item in final_status.get("data", {}).get("extract_result", []):
    fname = item.get("file_name", "unknown")
    state = item.get("state", "unknown")
    if state == "done":
        md_url = item.get("full_zip_url", "")
        # Try to get individual md content
        if "md_url" in item:
            md_url = item["md_url"]
        print(f"  ✓ {fname} -> {list(item.keys())}")
    else:
        print(f"  ✗ {fname} [{state}]")

# Save full status for debugging
with open(os.path.join(OUTPUT_DIR, "batch_status.json"), 'w') as f:
    json.dump(final_status, f, indent=2, ensure_ascii=False)
print(f"\nFull status saved to batch_status.json")
