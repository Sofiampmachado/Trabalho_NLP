import pandas as pd

base = pd.read_csv("results/baseline_preds.csv")
bert = pd.read_csv("results/bertimbau.csv")
llm = pd.read_csv("results/llm_llama3.1_8b_few_v2.csv")

assert (base["text"] == bert["text"]).all() and (base["text"] == llm["text"]).all()

df = pd.DataFrame({
    "text": base["text"],
    "label": base["label"],
    "baseline": base["pred"],
    "bertimbau": bert["pred"],
    "llm": llm["pred"],
})
df["n_wrong"] = sum((df[m] != df["label"]).astype(int)
                    for m in ["baseline", "bertimbau", "llm"])

print("Nº de métodos que erram cada tweet:")
print(df["n_wrong"].value_counts().sort_index())

# Tweets que os três métodos erram: provável ruído de anotação ou casos difíceis
hard = df[df["n_wrong"] == 3]
print("\nErrados pelos 3 métodos:", len(hard),
      "| destes, label=hate:", int(hard["label"].sum()))

# Erros do BERTimbau
fp = df[(df["bertimbau"] == 1) & (df["label"] == 0)]
fn = df[(df["bertimbau"] == 0) & (df["label"] == 1)]
print("BERTimbau: falsos positivos =", len(fp), "| falsos negativos =", len(fn))

# Amostras para analisar à mão
fp.sample(25, random_state=1).to_csv("results/_erros_FP.csv", index=False)
fn.sample(25, random_state=1).to_csv("results/_erros_FN.csv", index=False)
hard.sample(min(20, len(hard)), random_state=1).to_csv(
    "results/_erros_todos.csv", index=False)