import pickle
import numpy as np
from collections import defaultdict

with open("NATWORK/data/train_dataset_step_1.0.pkl", "rb") as f:
    train = pickle.load(f)

label_names = {0: "5G", 1: "jamming"}

by_label = defaultdict(list)
for item in train:
    sig = item["signal"]  # (2, 8192), ya normalizado (z-score global)
    mag = np.sqrt(sig[0] ** 2 + sig[1] ** 2)
    by_label[item["label"]].append(mag.mean())

print("Media de magnitud por fragmento (ya normalizado con z-score global), agrupado por clase:")
for label, vals in sorted(by_label.items()):
    vals = np.array(vals)
    name = label_names.get(label, str(label))
    print(
        f"label={label} ({name}) n={len(vals)} "
        f"mean_mag={vals.mean():.4f} std_mag={vals.std():.4f} "
        f"median={np.median(vals):.4f} p10={np.percentile(vals,10):.4f} p90={np.percentile(vals,90):.4f}"
    )
