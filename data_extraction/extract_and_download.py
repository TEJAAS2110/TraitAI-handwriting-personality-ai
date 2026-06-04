"""
Data Extraction Pipeline - Handwriting Personality Detection
============================================================
Downloads handwriting images and test screenshots from Google Drive,
extracts OCEAN scores using Groq Vision API, and creates a clean dataset.
"""

import os
import re
import csv
import json
import time
import base64
import requests
import pandas as pd
from pathlib import Path
from io import BytesIO
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# Configuration
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
HANDWRITING_DIR = DATA_DIR / "handwriting"
SCREENSHOTS_DIR = DATA_DIR / "screenshots"
OUTPUT_CSV = DATA_DIR / "dataset.csv"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
VISION_MODEL = "llama-3.2-90b-vision-preview"

# Google Sheets CSV export URLs
SHEET_URLS = [
    # Sheet 2 is superset of Sheet 1, so we only use Sheet 2 + Sheet 3
    "https://docs.google.com/spreadsheets/d/17UOsUazsYHt5Qb4JQkLiL9kzCYe_6tSrFfhOfEGkuSA/export?format=csv",
    "https://docs.google.com/spreadsheets/d/1haUb4mRFoknJt2V_FsmkP-kDwQm19ehXW0j7CDCEjX0/export?format=csv",
]

# =============================================================================
# Helper Functions
# =============================================================================

def extract_drive_id(url: str) -> str | None:
    """Extract Google Drive file ID from various URL formats."""
    if not url or not isinstance(url, str):
        return None
    
    patterns = [
        r'id=([a-zA-Z0-9_-]+)',
        r'/d/([a-zA-Z0-9_-]+)',
        r'open\?id=([a-zA-Z0-9_-]+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def download_from_drive(file_id: str, save_path: Path, max_retries: int = 3) -> bool:
    """Download a file from Google Drive using direct download URL."""
    if save_path.exists() and save_path.stat().st_size > 0:
        return True  # Already downloaded
    
    urls_to_try = [
        f"https://drive.google.com/uc?export=download&id={file_id}",
        f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t",
        f"https://lh3.googleusercontent.com/d/{file_id}",
    ]
    
    for attempt in range(max_retries):
        for url in urls_to_try:
            try:
                response = requests.get(url, timeout=30, allow_redirects=True)
                if response.status_code == 200 and len(response.content) > 1000:
                    # Check if it's actually an image (not an HTML error page)
                    content_type = response.headers.get('content-type', '')
                    if 'html' not in content_type.lower() or len(response.content) > 10000:
                        save_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(save_path, 'wb') as f:
                            f.write(response.content)
                        return True
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"  ✗ Failed to download {file_id}: {e}")
        time.sleep(1)
    
    return False


def image_to_base64(image_path: Path) -> str:
    """Convert an image file to base64 string."""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def extract_ocean_scores(image_path: Path) -> dict | None:
    """
    Extract OCEAN (Big Five) percentage scores from a Truity test screenshot
    using Groq Vision API with Llama 3.2 90B Vision.
    """
    if not GROQ_API_KEY:
        print("ERROR: GROQ_API_KEY not set in .env file!")
        return None
    
    base64_image = image_to_base64(image_path)
    
    # Determine image type
    suffix = image_path.suffix.lower()
    mime_type = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.webp': 'image/webp',
    }.get(suffix, 'image/jpeg')
    
    prompt = """Analyze this Big Five personality test results screenshot from Truity.com.

Extract the EXACT percentage scores for each of the 5 personality traits shown in the bar chart.
The traits are: Openness, Conscientiousness, Extraversion, Agreeableness, and Neuroticism.

Look at the horizontal bar chart carefully. Each bar represents a percentage from 0% to 100%.
Estimate the percentage as accurately as possible based on the bar length.

Return ONLY a JSON object in this exact format, with no other text:
{"openness": <number>, "conscientiousness": <number>, "extraversion": <number>, "agreeableness": <number>, "neuroticism": <number>}

Each value should be an integer between 0 and 100.
If you cannot determine a score, use -1 for that trait.
Return ONLY the JSON, nothing else."""

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        "temperature": 0.1,
        "max_tokens": 200,
    }
    
    try:
        response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        
        result = response.json()
        content = result["choices"][0]["message"]["content"].strip()
        
        # Try to extract JSON from the response
        json_match = re.search(r'\{[^}]+\}', content)
        if json_match:
            scores = json.loads(json_match.group())
            
            # Validate scores
            required_keys = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
            if all(k in scores for k in required_keys):
                # Clamp values to [0, 100]
                for key in required_keys:
                    val = scores[key]
                    if isinstance(val, (int, float)):
                        scores[key] = max(0, min(100, int(val)))
                    else:
                        scores[key] = -1
                return scores
        
        print(f"  ✗ Could not parse scores from response: {content[:100]}")
        return None
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 429:
            print("  ⏳ Rate limited, waiting 30 seconds...")
            time.sleep(30)
            return extract_ocean_scores(image_path)  # Retry
        print(f"  ✗ API error: {e}")
        return None
    except Exception as e:
        print(f"  ✗ Error extracting scores: {e}")
        return None


# =============================================================================
# Main Pipeline
# =============================================================================

def fetch_and_merge_sheets() -> pd.DataFrame:
    """Fetch all Google Sheets and merge into a single DataFrame."""
    print("=" * 60)
    print("📥 STEP 1: Fetching Google Sheets data...")
    print("=" * 60)
    
    all_records = []
    
    for i, url in enumerate(SHEET_URLS):
        print(f"\n  Fetching Sheet {i + 1}...")
        try:
            df = pd.read_csv(url)
            df.columns = df.columns.str.strip()
            print(f"  ✓ Sheet {i + 1}: {len(df)} entries")
            
            # Normalize column names
            col_map = {}
            for col in df.columns:
                col_lower = col.lower()
                if 'name' in col_lower:
                    col_map[col] = 'full_name'
                elif 'handwriting' in col_lower or 'upload' in col_lower:
                    col_map[col] = 'handwriting_url'
                elif 'screenshot' in col_lower or 'response' in col_lower:
                    col_map[col] = 'screenshot_url'
                elif 'timestamp' in col_lower:
                    col_map[col] = 'timestamp'
                elif 'age' in col_lower:
                    col_map[col] = 'age'
                elif 'email' in col_lower:
                    col_map[col] = 'email'
                elif 'college' in col_lower or 'collage' in col_lower:
                    col_map[col] = 'college'
            
            df = df.rename(columns=col_map)
            df['source_sheet'] = i + 1
            
            # Keep only necessary columns
            keep_cols = ['full_name', 'handwriting_url', 'screenshot_url', 'source_sheet']
            for optional in ['age', 'email', 'college', 'timestamp']:
                if optional in df.columns:
                    keep_cols.append(optional)
            
            df = df[[c for c in keep_cols if c in df.columns]]
            all_records.append(df)
            
        except Exception as e:
            print(f"  ✗ Failed to fetch Sheet {i + 1}: {e}")
    
    # Merge all sheets
    merged = pd.concat(all_records, ignore_index=True)
    
    # Clean names
    merged['full_name'] = merged['full_name'].str.strip()
    
    # Remove rows with missing URLs
    merged = merged.dropna(subset=['handwriting_url', 'screenshot_url'])
    
    # Extract Google Drive file IDs
    merged['handwriting_id'] = merged['handwriting_url'].apply(extract_drive_id)
    merged['screenshot_id'] = merged['screenshot_url'].apply(extract_drive_id)
    
    # Remove rows where we couldn't extract file IDs
    merged = merged.dropna(subset=['handwriting_id', 'screenshot_id'])
    
    # Deduplicate by handwriting_id (same image = same person)
    before_dedup = len(merged)
    merged = merged.drop_duplicates(subset=['handwriting_id'], keep='first')
    after_dedup = len(merged)
    
    print(f"\n  📊 Total entries: {before_dedup}")
    print(f"  📊 After deduplication: {after_dedup}")
    print(f"  📊 Duplicates removed: {before_dedup - after_dedup}")
    
    return merged.reset_index(drop=True)


def download_all_images(df: pd.DataFrame) -> pd.DataFrame:
    """Download all handwriting images and test screenshots from Google Drive."""
    print("\n" + "=" * 60)
    print("📥 STEP 2: Downloading images from Google Drive...")
    print("=" * 60)
    
    HANDWRITING_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    handwriting_paths = []
    screenshot_paths = []
    valid_rows = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Downloading"):
        hw_id = row['handwriting_id']
        ss_id = row['screenshot_id']
        
        # Create filenames using index for uniqueness
        hw_path = HANDWRITING_DIR / f"hw_{idx:04d}_{hw_id[:8]}.jpg"
        ss_path = SCREENSHOTS_DIR / f"ss_{idx:04d}_{ss_id[:8]}.jpg"
        
        hw_success = download_from_drive(hw_id, hw_path)
        ss_success = download_from_drive(ss_id, ss_path)
        
        if hw_success and ss_success:
            handwriting_paths.append(str(hw_path.relative_to(PROJECT_ROOT)))
            screenshot_paths.append(str(ss_path.relative_to(PROJECT_ROOT)))
            valid_rows.append(idx)
        else:
            handwriting_paths.append(None)
            screenshot_paths.append(None)
            if not hw_success:
                print(f"  ✗ Failed: handwriting image for {row['full_name']}")
            if not ss_success:
                print(f"  ✗ Failed: screenshot for {row['full_name']}")
        
        # Small delay to avoid rate limiting
        time.sleep(0.3)
    
    df['handwriting_path'] = handwriting_paths
    df['screenshot_path'] = screenshot_paths
    
    # Filter to only valid rows
    df_valid = df.dropna(subset=['handwriting_path', 'screenshot_path'])
    
    print(f"\n  ✓ Successfully downloaded: {len(df_valid)}/{len(df)} pairs")
    
    return df_valid.reset_index(drop=True)


def extract_all_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Extract OCEAN scores from all test screenshots using Groq Vision API."""
    print("\n" + "=" * 60)
    print("🧠 STEP 3: Extracting OCEAN scores using Groq Vision API...")
    print("=" * 60)
    
    scores_data = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Extracting"):
        screenshot_path = PROJECT_ROOT / row['screenshot_path']
        
        # Check if scores already extracted (in case of resume)
        cache_file = screenshot_path.with_suffix('.json')
        if cache_file.exists():
            with open(cache_file, 'r') as f:
                scores = json.load(f)
            scores_data.append(scores)
            continue
        
        scores = extract_ocean_scores(screenshot_path)
        
        if scores:
            # Cache the result
            with open(cache_file, 'w') as f:
                json.dump(scores, f)
            scores_data.append(scores)
            print(f"  ✓ {row['full_name']}: O={scores['openness']}%, C={scores['conscientiousness']}%, "
                  f"E={scores['extraversion']}%, A={scores['agreeableness']}%, N={scores['neuroticism']}%")
        else:
            scores_data.append({
                'openness': -1, 'conscientiousness': -1, 
                'extraversion': -1, 'agreeableness': -1, 'neuroticism': -1
            })
            print(f"  ✗ Failed to extract scores for {row['full_name']}")
        
        # Rate limiting - Groq free tier: 30 requests/minute
        time.sleep(2.5)
    
    # Add scores to dataframe
    scores_df = pd.DataFrame(scores_data)
    df = pd.concat([df, scores_df], axis=1)
    
    # Add H/M/L classifications
    # Thresholds: Low (0-35%), Medium (36-65%), High (66-100%)
    for trait in ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']:
        df[f'{trait}_level'] = df[trait].apply(
            lambda x: 'Low' if x <= 35 else ('Medium' if x <= 65 else 'High') if x >= 0 else 'Unknown'
        )
    
    # Filter out rows with failed extraction
    valid = df[(df['openness'] >= 0) & (df['conscientiousness'] >= 0) & 
               (df['extraversion'] >= 0) & (df['agreeableness'] >= 0) & 
               (df['neuroticism'] >= 0)]
    
    print(f"\n  ✓ Successfully extracted scores: {len(valid)}/{len(df)}")
    
    return valid.reset_index(drop=True)


def create_final_dataset(df: pd.DataFrame) -> None:
    """Create the final clean dataset CSV."""
    print("\n" + "=" * 60)
    print("💾 STEP 4: Creating final dataset...")
    print("=" * 60)
    
    # Select and rename columns for the final dataset
    final_cols = [
        'full_name', 'handwriting_path',
        'openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism',
        'openness_level', 'conscientiousness_level', 'extraversion_level', 
        'agreeableness_level', 'neuroticism_level'
    ]
    
    final_df = df[final_cols].copy()
    
    # Save to CSV
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_CSV, index=False)
    
    print(f"\n  ✓ Dataset saved to: {OUTPUT_CSV}")
    print(f"  📊 Total samples: {len(final_df)}")
    print(f"\n  📊 Score distributions:")
    for trait in ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']:
        print(f"     {trait.capitalize():20s}: mean={final_df[trait].mean():.1f}%, "
              f"std={final_df[trait].std():.1f}%, "
              f"min={final_df[trait].min()}%, max={final_df[trait].max()}%")
    
    print(f"\n  📊 Level distributions:")
    for trait in ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']:
        level_col = f'{trait}_level'
        counts = final_df[level_col].value_counts()
        print(f"     {trait.capitalize():20s}: " + 
              ", ".join([f"{k}={v}" for k, v in counts.items()]))


def main():
    """Run the complete data extraction pipeline."""
    print("\n" + "🚀" * 30)
    print("  HANDWRITING PERSONALITY DETECTION — DATA EXTRACTION PIPELINE")
    print("🚀" * 30 + "\n")
    
    # Step 1: Fetch and merge sheets
    df = fetch_and_merge_sheets()
    
    # Step 2: Download all images
    df = download_all_images(df)
    
    # Step 3: Extract OCEAN scores
    df = extract_all_scores(df)
    
    # Step 4: Create final dataset
    create_final_dataset(df)
    
    print("\n" + "✅" * 30)
    print("  DATA EXTRACTION COMPLETE!")
    print("✅" * 30 + "\n")


if __name__ == "__main__":
    main()
