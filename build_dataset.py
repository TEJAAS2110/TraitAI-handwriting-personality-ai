"""
build_dataset.py — FINAL VERSION (OpenAI GPT-4o-mini Vision)
Run: pip install openai pandas Pillow python-dotenv tqdm
     python build_dataset.py
"""
import os, json, time, re, base64
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()

HANDWRITING_DIR = Path("data/handwriting")
SCREENSHOTS_DIR = Path("data/screenshots")
OUTPUT_CSV      = Path("data/dataset.csv")
TRAITS          = ["openness","conscientiousness","extraversion","agreeableness","neuroticism"]
VALID_EXTS      = {".jpg",".jpeg",".png",".webp"}

def get_person_key(filename):
    stem  = Path(filename).stem
    parts = stem.split("_")
    if parts and re.match(r'^[A-Za-z0-9\-]{4,12}$', parts[-1]) and not parts[-1].isalpha():
        parts = parts[:-1]
    return "_".join(parts).lower()

def is_valid_image(path):
    try:
        from PIL import Image
        with Image.open(path) as img: img.verify()
        return True
    except: return False

def load_json_scores(json_path):
    try:
        data = json.loads(json_path.read_text())
        if all(t in data for t in TRAITS):
            return {t: float(data[t]) for t in TRAITS}
    except: pass
    return None

def image_to_base64(path):
    with open(path,"rb") as f: return base64.b64encode(f.read()).decode()

def get_mime(path):
    return {"jpg":"image/jpeg","jpeg":"image/jpeg","png":"image/png","webp":"image/webp"}.get(path.suffix.lower().lstrip("."),"image/jpeg")

PROMPT = """This is a Truity Big Five personality test screenshot with 5 horizontal percentage bars.
Read the EXACT percentage for each trait. Return ONLY JSON, no markdown:
{"openness": 72, "conscientiousness": 58, "extraversion": 45, "agreeableness": 81, "neuroticism": 34}"""

def setup_openai():
    from openai import OpenAI
    key = os.getenv("OPENAI_API_KEY","").strip()
    if not key: raise ValueError("Add OPENAI_API_KEY=sk-... to your .env file")
    c = OpenAI(api_key=key)
    print("✅ OpenAI GPT-4o-mini Vision connected")
    return c

def extract_with_openai(client, img_path, save_json, retries=3):
    b64 = image_to_base64(img_path)
    mime = get_mime(img_path)
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini", max_tokens=150,
                messages=[{"role":"user","content":[
                    {"type":"text","text":PROMPT},
                    {"type":"image_url","image_url":{"url":f"data:{mime};base64,{b64}"}}
                ]}]
            )
            raw = re.sub(r"```json\s*|```","",resp.choices[0].message.content).strip()
            m = re.search(r'\{[^}]+\}', raw, re.DOTALL)
            if not m: raise ValueError(f"No JSON: {raw[:100]}")
            scores = {t: float(json.loads(m.group())[t]) for t in TRAITS}
            save_json.write_text(json.dumps(scores, indent=2))
            return scores
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            time.sleep(2**attempt)
    return None

def save_csv(rows):
    if not rows: return
    df = pd.DataFrame(rows)[["image_filename"]+TRAITS]
    df.drop_duplicates(subset="image_filename",keep="last",inplace=True)
    df.to_csv(OUTPUT_CSV, index=False)

def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    hw_map = {get_person_key(f.name): f for f in HANDWRITING_DIR.iterdir() if f.suffix.lower() in VALID_EXTS}
    ss_map = {}
    for f in SCREENSHOTS_DIR.iterdir():
        if f.suffix.lower() in VALID_EXTS:
            k = get_person_key(f.name)
            ss_map[k] = {"img":f, "json": f.with_suffix(".json") if f.with_suffix(".json").exists() else None}

    matched = sorted(set(hw_map) & set(ss_map))
    print(f"Handwriting: {len(hw_map)} | Screenshots: {len(ss_map)} | Matched: {len(matched)}")

    done_names, rows = set(), []
    if OUTPUT_CSV.exists():
        df_e = pd.read_csv(OUTPUT_CSV)
        done_names = set(df_e["image_filename"].tolist())
        rows = df_e.to_dict("records")
        print(f"Already done: {len(done_names)} rows")

    need_api = []
    for key in matched:
        hw_file = hw_map[key]
        ss_info = ss_map[key]
        if hw_file.name in done_names: continue
        if ss_info["json"]:
            scores = load_json_scores(ss_info["json"])
            if scores:
                rows.append({"image_filename": hw_file.name, **scores})
                continue
        if not is_valid_image(ss_info["img"]):
            print(f"  SKIP corrupted: {ss_info['img'].name}"); continue
        need_api.append({"key":key,"hw_file":hw_file,"ss_img":ss_info["img"],"save_json":ss_info["img"].with_suffix(".json")})

    print(f"From JSON/CSV: {len(rows)} | Need API: {len(need_api)}")

    if need_api:
        client = setup_openai()
        for i, item in enumerate(tqdm(need_api, desc="Extracting")):
            scores = extract_with_openai(client, item["ss_img"], item["save_json"])
            if scores:
                rows.append({"image_filename": item["hw_file"].name, **scores})
                tqdm.write(f"  ✅ {item['key']}: O={scores['openness']:.0f} C={scores['conscientiousness']:.0f} E={scores['extraversion']:.0f} A={scores['agreeableness']:.0f} N={scores['neuroticism']:.0f}")
            else:
                tqdm.write(f"  ❌ FAILED: {item['key']}")
            if (i+1) % 5 == 0: save_csv(rows)
            time.sleep(0.5)

    save_csv(rows)
    df = pd.read_csv(OUTPUT_CSV)
    print(f"\n✅ DONE — {len(df)} rows saved to {OUTPUT_CSV}")
    print("Score averages:"); [print(f"  {t}: {df[t].mean():.1f}") for t in TRAITS]
    print("\n>>> NEXT: Upload dataset.csv + data/handwriting/ to Google Colab and run training <<<")

if __name__ == "__main__":
    main()