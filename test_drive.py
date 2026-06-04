import requests
r = requests.get('https://drive.google.com/uc?export=download&id=1yUiChc7lShKZe3mbx1HIKM6VbiEryydG', timeout=15)
print(f'Status: {r.status_code}')
print(f'Size: {len(r.content)} bytes')
ct = r.headers.get('content-type', 'unknown')
print(f'Type: {ct}')
if 'html' in ct.lower():
    print('RESULT: Got HTML page (not an image) - Drive files need public access')
    print(r.content[:500].decode('utf-8', errors='ignore'))
else:
    print('RESULT: Got actual file content!')
    with open('test_download.jpg', 'wb') as f:
        f.write(r.content)
    print('Saved to test_download.jpg')
