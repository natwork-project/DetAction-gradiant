import pickle, numpy as np
from collections import defaultdict
with open("data/train_dataset_step_1.0.pkl","rb") as f: train = pickle.load(f)
by = defaultdict(list)
for it in train:
  s = it["signal"];by[it["label"]].append(float(np.sqrt(s[0]**2+s[1]**2).mean()))
for lab in sorted(by):
  v = np.array(by[lab]); name = {0:"5G",1:"jamming"}[lab]
  print(f"label={lab} ({name}) n={len(v)}")
  for t in (1e-4, 1e-3, 1e-2, 1e-1):
    print(f"   frac(mag<{t:g}) = {100*(v<t).mean():.1f}%")
