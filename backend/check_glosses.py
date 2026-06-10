import json

with open('wlasl_data/WLASL_parsed_data.json', 'r') as f:
    data = json.load(f)

# Find unique glosses
glosses = set()
for item in data:
    glosses.add(item.get('gloss', ''))

# Check for our target words
target_words = ['how', 'you', 'are', 'what', 'name', 'my', 'your', 'good', 'morning',
                'thank', 'please', 'help', 'want', 'need', 'like', 'love', 'sorry',
                'happy', 'sad', 'yes', 'no', 'hello', 'bye', 'fine', 'friend',
                'where', 'who', 'why', 'eat', 'drink', 'water', 'food']

print(f'Total glosses in dataset: {len(glosses)}')
print()
print('Target words found:')
for w in target_words:
    found = w in glosses
    count = sum(1 for item in data if item.get('gloss') == w)
    status = 'YES' if found else 'NO'
    print(f'  {w}: {status} ({count} videos)')

print()
print('Sample of all glosses (first 50 alphabetically):')
for g in sorted(glosses)[:50]:
    print(f'  {g}')
