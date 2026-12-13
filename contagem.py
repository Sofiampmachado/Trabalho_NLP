import pandas as pd

FICHEIROS = ["_erros_FP", "_erros_FN", "_erros_todos"]
partes = []

for f in FICHEIROS:
    df = pd.read_csv(f"results/{f}.csv", sep=None, engine="python")
    if "categoria" not in df.columns:
        print(f"\n{f}: sem coluna 'categoria', ignorado")
        continue
    df = df.dropna(subset=["categoria"])
    df["categoria"] = df["categoria"].str.strip().str.lower()
    print(f"\n=== {f} (n={len(df)}) ===")
    print(df["categoria"].value_counts())
    df["ficheiro"] = f
    partes.append(df)

if partes:
    tudo = pd.concat(partes)
    resumo = pd.crosstab(tudo["categoria"], tudo["ficheiro"], margins=True)
    print("\n=== Resumo ===")
    print(resumo)
    print("\n=== Percentagem do total ===")
    print((tudo["categoria"].value_counts(normalize=True) * 100).round(1))
    resumo.to_csv("results/_resumo_categorias.csv")