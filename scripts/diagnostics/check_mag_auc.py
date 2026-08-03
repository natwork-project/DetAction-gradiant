import pickle, numpy as np
with open("data/train_dataset_step_1.0.pkl","rb") as f: train = pickle.load(f)
mag = np.array([float(np.sqrt(it["signal"][0]**2+it["signal"][1]**2).mean()) for it in train])
lab = np.array([it["label"] for it in train])
def auc(m, y):
  r = np.argsort(np.argsort(m)) + 1.0
  n1, n0 = (y==1).sum(), (y==0).sum()
  return (r[y==1].sum() - n1*(n1+1)/2) / (n1*n0)
print(f"AUC solo-magnitud, TODOS   : {auc(mag, lab):.4f}  (n={len(lab)})")
e = mag < 1e-3
print(f"AUC solo-magnitud, VACIOS  : {auc(mag[e], lab[e]):.4f}  (n={e.sum()})")
print(f"AUC solo-magnitud, NO vacios: {auc(mag[~e], lab[~e]):.4f}  (n={(~e).sum()})")
