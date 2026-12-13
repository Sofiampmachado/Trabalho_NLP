import pandas as pd
from sklearn.model_selection import train_test_split

URL = ("https://github.com/paulafortuna/Portuguese-Hate-Speech-Dataset/raw/"
       "master/2019-05-28_portuguese_hate_speech_binary_classification.csv")

def prepare(seed=42):
    df = pd.read_csv(URL)
    print(df.columns.tolist())
    label_col = "hatespeech_comb"
    df = df.rename(columns={label_col: "label"})[["text", "label"]].dropna()
    df["label"] = df["label"].astype(int)
    train, test = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=seed)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print(len(train), len(test), df["label"].mean())

if __name__ == "__main__":
    prepare()