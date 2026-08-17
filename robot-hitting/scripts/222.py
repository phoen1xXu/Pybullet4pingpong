import numpy as np
data = np.load('data/expert_demos.npz', allow_pickle=True)
print("keys:", data.files)
for k in data.files:
    arr = data[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")
