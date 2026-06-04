"""
TraitAI — Full Data Extraction Pipeline
Downloads all images + extracts OCEAN scores via Groq Vision API
"""
import os, re, csv, json, time, requests, base64, sys
from pathlib import Path
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

DATA_DIR = Path("data")
HW_DIR = DATA_DIR / "handwriting"
SS_DIR = DATA_DIR / "screenshots"
HW_DIR.mkdir(parents=True, exist_ok=True)
SS_DIR.mkdir(parents=True, exist_ok=True)

SHEETS = [
    "https://docs.google.com/spreadsheets/d/1CFN2nl-0FLcpCCzvg8qBBfgflQYVK9svEYw70suakTc/export?format=csv",
    "https://docs.google.com/spreadsheets/d/17UOsUazsYHt5Qb4JQkLiL9kzCYe_6tSrFfhOfEGkuSA/export?format=csv",
    "https://docs.google.com/spreadsheets/d/1haUb4mRFoknJt2V_FsmkP-kDwQm19ehXW0j7CDCEjX0/export?format=csv",
]

def extract_drive_id(url):
    if not url: return None
    m = re.search(r'id=([a-zA-Z0-9_-]+)', str(url))
    return m.group(1) if m else None

def download_drive_file(file_id, save_path):
    if save_path.exists() and save_path.stat().st_size > 1000:
        return True
    url = f"https://drive.google.com/uc?export=download&confirm=t&id={file_id}"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200 and 'image' in r.headers.get('content-type', ''):
            save_path.write_bytes(r.content)
            return True
        # Try alternative URL
        url2 = f"https://lh3.googleusercontent.com/d/{file_id}"
        r2 = requests.get(url2, timeout=30)
        if r2.status_code == 200 and len(r2.content) > 1000:
            save_path.write_bytes(r2.content)
            return True
    except Exception as e:
        print(f"    [X] Download error: {e}")
    return False

def extract_ocean_groq(image_path):
    """Extract OCEAN scores from Truity screenshot using Groq Vision."""
    cache_path = image_path.with_suffix('.json')
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    img_bytes = image_path.read_bytes()
    b64 = base64.b64encode(img_bytes).decode()
    ext = image_path.suffix.lower().replace('.', '')
    if ext == 'jpg': ext = 'jpeg'
    mime = f"image/{ext}" if ext in ['jpeg','png','webp','gif'] else "image/jpeg"

    prompt = """Look at this Big Five personality test results screenshot. Extract the percentage score for each trait.

Return ONLY a JSON object in this exact format (no other text):
{"openness": <number>, "conscientiousness": <number>, "extraversion": <number>, "agreeableness": <number>, "neuroticism": <number>}

Each value should be 0-100. If you can't read a score clearly, estimate it from the bar chart position."""

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.2-90b-vision-preview",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        ]}],
        "temperature": 0.1,
        "max_tokens": 200,
    }

    try:
        r = requests.post(GROQ_URL, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        # Extract JSON from response
        json_match = re.search(r'\{[^}]+\}', text)
        if json_match:
            scores = json.loads(json_match.group())
            # Validate
            traits = ['openness','conscientiousness','extraversion','agreeableness','neuroticism']
            valid = all(t in scores and 0 <= float(scores[t]) <= 100 for t in traits)
            if valid:
                scores = {t: float(scores[t]) for t in traits}
                cache_path.write_text(json.dumps(scores))
                return scores
    except Exception as e:
        print(f"    [X] Groq API error: {e}")
    return None

def get_level(score):
    if score <= 35: return 'Low'
    elif score <= 65: return 'Medium'
    else: return 'High'

# ============ MAIN ============
print("=" * 60)
print("TraitAI — Data Extraction Pipeline")
print("=" * 60)

# Step 1: Parse all sheets
print("\n[1] Step 1: Parsing Google Sheets...")
all_rows = []
for i, url in enumerate(SHEETS):
    print(f"  Sheet {i+1}...")
    r = requests.get(url, timeout=30)
    lines = r.text.strip().split('\n')
    reader = csv.reader(lines)
    header = next(reader)
    # Normalize headers
    header = [h.strip().lower() for h in header]
    for row in reader:
        if len(row) < 4: continue
        row = [c.strip() for c in row]
        name = row[1] if len(row) > 1 else ''
        if not name: continue
        # Find handwriting and screenshot URLs
        hw_url = ss_url = None
        for c in row:
            if 'drive.google.com' in str(c):
                if hw_url is None:
                    hw_url = c
                else:
                    ss_url = c
        if hw_url:
            all_rows.append({'name': name, 'hw_url': hw_url, 'ss_url': ss_url})

# Deduplicate by name
seen = set()
unique_rows = []
for r in all_rows:
    key = r['name'].lower().strip()
    if key not in seen:
        seen.add(key)
        unique_rows.append(r)

print(f"  [OK] Found {len(unique_rows)} unique entries (from {len(all_rows)} total)")

# Step 2: Download images
print(f"\n[2] Step 2: Downloading images...")
download_ok = 0
download_fail = 0
for i, row in enumerate(unique_rows):
    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', row['name'].lower().strip())[:30]
    
    # Download handwriting
    hw_id = extract_drive_id(row['hw_url'])
    if hw_id:
        hw_path = HW_DIR / f"{safe_name}_{hw_id[:8]}.jpg"
        row['hw_path'] = str(hw_path)
        ok = download_drive_file(hw_id, hw_path)
        if ok:
            download_ok += 1
        else:
            download_fail += 1
            row['hw_path'] = None
    
    # Download screenshot
    ss_id = extract_drive_id(row.get('ss_url', ''))
    if ss_id:
        ss_path = SS_DIR / f"{safe_name}_{ss_id[:8]}.jpg"
        row['ss_path'] = str(ss_path)
        download_drive_file(ss_id, ss_path)
    
    if (i+1) % 10 == 0 or i == len(unique_rows)-1:
        print(f"  [{i+1}/{len(unique_rows)}] Downloaded: {download_ok} ok, {download_fail} failed")

print(f"  [OK] Downloads complete: {download_ok} images")

# Step 3: Extract OCEAN scores
print(f"\n[3] Step 3: Extracting OCEAN scores via Groq Vision API...")
scores_ok = 0
scores_fail = 0
for i, row in enumerate(unique_rows):
    ss_path = row.get('ss_path')
    if ss_path and Path(ss_path).exists() and Path(ss_path).stat().st_size > 1000:
        scores = extract_ocean_groq(Path(ss_path))
        if scores:
            row['scores'] = scores
            scores_ok += 1
            print(f"  [{i+1}/{len(unique_rows)}] OK {row['name'][:25]:25s} O:{scores['openness']:.0f} C:{scores['conscientiousness']:.0f} E:{scores['extraversion']:.0f} A:{scores['agreeableness']:.0f} N:{scores['neuroticism']:.0f}")
        else:
            scores_fail += 1
            print(f"  [{i+1}/{len(unique_rows)}] FAIL {row['name'][:25]:25s} - Failed to extract")
        time.sleep(2)  # Rate limit
    else:
        scores_fail += 1
        print(f"  [{i+1}/{len(unique_rows)}] SKIP {row['name'][:25]:25s} - No screenshot")

print(f"  [OK] Extracted: {scores_ok} scores, {scores_fail} failed")

# Step 4: Build dataset.csv
print(f"\n[4] Step 4: Building dataset.csv...")
csv_path = DATA_DIR / "dataset.csv"
valid = 0
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['name','handwriting_path','openness','conscientiousness','extraversion',
                'agreeableness','neuroticism','openness_level','conscientiousness_level',
                'extraversion_level','agreeableness_level','neuroticism_level'])
    for row in unique_rows:
        if row.get('hw_path') and row.get('scores') and Path(row['hw_path']).exists():
            s = row['scores']
            w.writerow([
                row['name'], row['hw_path'],
                s['openness'], s['conscientiousness'], s['extraversion'],
                s['agreeableness'], s['neuroticism'],
                get_level(s['openness']), get_level(s['conscientiousness']),
                get_level(s['extraversion']), get_level(s['agreeableness']),
                get_level(s['neuroticism'])
            ])
            valid += 1

print(f"  [OK] Dataset saved to {csv_path}")
print(f"\n{'='*60}")
print(f"DONE! {valid} valid samples ready for training")
print(f"{'='*60}")
