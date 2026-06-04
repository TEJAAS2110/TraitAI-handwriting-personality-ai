"""
build_from_jsons.py — Reads ALL existing JSON files + handles HTML fake images
No API needed for files that already have JSONs.
Run: python build_from_jsons.py
"""
import json, re
from pathlib import Path
import pandas as pd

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

# Build maps
hw_map = {get_person_key(f.name): f
          for f in HANDWRITING_DIR.iterdir()
          if f.suffix.lower() in VALID_EXTS}

# For screenshots, collect ALL json files regardless of image status
json_map = {}
for f in SCREENSHOTS_DIR.iterdir():
    if f.suffix.lower() == ".json":
        k = get_person_key(f.name)
        json_map[k] = f

matched = sorted(set(hw_map) & set(json_map))
print(f"Handwriting files : {len(hw_map)}")
print(f"JSON score files  : {len(json_map)}")
print(f"Matched pairs     : {len(matched)}")

rows = []
failed = []

for key in matched:
    hw_file   = hw_map[key]
    json_file = json_map[key]
    try:
        data = json.loads(json_file.read_text())
        if all(t in data for t in TRAITS):
            scores = {t: float(data[t]) for t in TRAITS}
            rows.append({"image_filename": hw_file.name, **scores})
        else:
            failed.append(f"{key} (missing traits: {[t for t in TRAITS if t not in data]})")
    except Exception as e:
        failed.append(f"{key} (error: {e})")

df = pd.DataFrame(rows)[["image_filename"] + TRAITS]
df.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ Saved {len(df)} rows to {OUTPUT_CSV}")
print(f"❌ Failed: {len(failed)}")
if failed:
    for f in failed: print(f"   {f}")

print("\nScore averages:")
for t in TRAITS:
    print(f"  {t:22s}: {df[t].mean():.1f}")

# List who still needs extraction (has hw image but NO json)
no_json = []
for key in sorted(set(hw_map) - set(json_map)):
    no_json.append(hw_map[key].name)

if no_json:
    print(f"\n⚠  {len(no_json)} people have NO json at all (need API extraction):")
    for n in no_json: print(f"   {n}")
else:
    print("\n✅ Everyone has a JSON — no API calls needed!")

print(f"\n>>> dataset.csv is ready with {len(df)} rows <<<")