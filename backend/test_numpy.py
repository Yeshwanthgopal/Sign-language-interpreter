import numpy as np
norm = np.array([
    [[10, 10, 10], [20, 20, 20], [30, 30, 30]]
])
print("Original:")
print(norm)

for t in range(norm.shape[0]):
    if np.any(norm[t, 0]):
        norm[t, :] -= norm[t, 0]

print("Modified:")
print(norm)
