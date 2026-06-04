"""
check_corrupted.py
Run this to see WHY the "corrupted" images are failing.
Just drops this file in your project root and run: python check_corrupted.py
"""
import os
from pathlib import Path

SCREENSHOTS_DIR = Path("data/screenshots")
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

print("Checking all screenshot files...\n")

for f in sorted(SCREENSHOTS_DIR.iterdir()):
    if f.suffix.lower() not in VALID_EXTS:
        print(f"WRONG EXT : {f.name}")
        continue
    try:
        from PIL import Image
        with Image.open(f) as img:
            img.verify()
        # If we get here, image is fine
    except Exception as e:
        # Try to read raw bytes to detect actual format
        try:
            with open(f, "rb") as raw:
                header = raw.read(16)
            hex_header = header.hex()
            
            # Detect real format from magic bytes
            if header[:4] == b'%PDF':
                fmt = "PDF (not an image!)"
            elif header[:8] == b'\x89PNG\r\n\x1a\n':
                fmt = "PNG (but verify failed?)"
            elif header[:2] == b'\xff\xd8':
                fmt = "JPEG (but verify failed?)"
            elif header[:4] in (b'II*\x00', b'MM\x00*'):
                fmt = "TIFF"
            elif header[:2] == b'BM':
                fmt = "BMP"
            elif header[:6] in (b'GIF87a', b'GIF89a'):
                fmt = "GIF"
            elif header[:4] == b'RIFF':
                fmt = "WEBP/RIFF"
            elif b'<html' in header.lower() or b'<!doc' in header.lower():
                fmt = "HTML file (not an image!)"
            else:
                fmt = f"Unknown (hex: {hex_header[:20]})"
            
            print(f"FAIL [{fmt}] : {f.name}")
            print(f"       Error: {e}")
        except Exception as e2:
            print(f"UNREADABLE : {f.name} — {e2}")

print("\nDone.")