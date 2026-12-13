import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from evaluate import report

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True),
    LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(train["text"], train["label"])

test["pred"] = model.predict(test["text"])
test.to_csv("results/baseline_preds.csv", index=False)
report(test["label"], test["pred"], "TF-IDF + LR")