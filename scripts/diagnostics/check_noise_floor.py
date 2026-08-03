import pickle, numpy as np
from collections import defaultdict
with open("data/train_dataset_step_1.0.pkl","rb") as f: train = pickle.load(f)
by = defaultdict(list)
for it in train:
  s = it["signal"]; m = float(np.sqrt(s[0]**2+s[1]**2).mean())
  if m < 1e-3: by[it["label"]].append(m)
print("Solo fragmentos VACIOS (mag < 1e-3):")
for lab in sorted(by):
  v = np.array(by[lab]); name = {0:"5G",1:"jamming"}[lab]
  print(f"label={lab} ({name}) n={len(v)} mean={v.mean():.3e} "f"p25={np.percentile(v,25):.3e} median={np.median(v):.3e} p75={np.percentile(v,75):.3e}")

