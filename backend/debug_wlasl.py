"""Debug script to inspect the WLASL landmark data structure."""
import numpy as np
import json
import os

WLASL_DATA_DIR = os.path.join(os.path.dirname(__file__), 'wlasl_data')

print("Loading metadata...")
with open(os.path.join(WLASL_DATA_DIR, 'WLASL_parsed_data.json'), 'r') as f:
    metadata = json.load(f)

print(f"Metadata entries: {len(metadata)}")
print(f"First entry keys: {list(metadata[0].keys())}")
print(f"First entry: {metadata[0]}")
print()

# Check a few entries for "how"
how_indices = []
for i, item in enumerate(metadata):
    if item.get('gloss') == 'how':
        how_indices.append(i)
        print(f"  'how' at index {i}: {item}")

print(f"\nFound {len(how_indices)} 'how' entries")

print("\nLoading landmarks...")
landmarks = np.load(os.path.join(WLASL_DATA_DIR, 'landmarks_V1.npz'), allow_pickle=True)
keys = list(landmarks.keys())
print(f"Total keys in npz: {len(keys)}")
print(f"First 10 keys: {keys[:10]}")

# Check if metadata indices match npz keys
if how_indices:
    test_key = str(how_indices[0])
    if test_key in landmarks:
        data = landmarks[test_key]
        print(f"\nKey '{test_key}' (how) shape: {data.shape}")
        print(f"  dtype: {data.dtype}")
        print(f"  min: {np.nanmin(data)}, max: {np.nanmax(data)}")
        print(f"  sample values [0][0]: {data[0][0] if len(data.shape) >= 2 else data[0]}")
    else:
        print(f"\nKey '{test_key}' NOT found in npz!")
        # Try to find what keys look like
        print(f"Sample keys: {keys[:20]}")

# Check a random existing key
if keys:
    sample = landmarks[keys[0]]
    print(f"\nRandom key '{keys[0]}' shape: {sample.shape}, dtype: {sample.dtype}")
    if len(sample.shape) >= 2:
        print(f"  First frame first 5 values: {sample[0][:5]}")
