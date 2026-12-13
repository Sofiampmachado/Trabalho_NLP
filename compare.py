import glob
import os
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score

rows = []
for path in sorted(glob.glob("results/*.csv")):
    df = pd.read_csv(path)
    if "pred" not in df.columns or "label" not in df.columns:
        continue
    p, r, f, _ = precision_recall_fscore_support(
        df["label"], df["pred"], labels=[1], zero_division=0)
    rows.append({
        "método": os.path.basename(path).replace(".csv", ""),
        "n": len(df),
        "accuracy": accuracy_score(df["label"], df["pred"]),
        "P(hate)": p[0],
        "R(hate)": r[0],
        "F1(hate)": f[0],
        "macro-F1": f1_score(df["label"], df["pred"], average="macro"),
    })

table = pd.DataFrame(rows).round(3)
print(table.to_string(index=False))
table.to_csv("results/_summary.csv", index=False)