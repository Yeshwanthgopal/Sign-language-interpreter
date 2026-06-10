import urllib.request
import json
import time

url = 'https://api.github.com/search/code?q=filename:model.tflite+asl'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode())
        for item in data.get('items', [])[:10]:
            print(f"Repo: {item['repository']['full_name']}, Path: {item['path']}")
            
            # Try to get the sign map too
            repo_name = item['repository']['full_name']
            print(f"  Raw URL: https://raw.githubusercontent.com/{repo_name}/main/{item['path']}")
except Exception as e:
    print('Error:', e)
