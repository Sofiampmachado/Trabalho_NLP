import sys
import pandas as pd
import ollama
from tqdm import tqdm
from evaluate import report

MODEL = "llama3.1:8b"
MODE = sys.argv[1] if len(sys.argv) > 1 else "zero"     # zero | few
PROMPT = sys.argv[2] if len(sys.argv) > 2 else "v1"     # v1 | v2
N = int(sys.argv[3]) if len(sys.argv) > 3 else None     # subamostra opcional

PROMPTS = {
    "v1": (
        "És um classificador de moderação de conteúdo. Define-se discurso de "
        "ódio como linguagem que ataca, diminui ou incita à violência ou ao "
        "ódio contra grupos com base em características como origem, religião, "
        "género, orientação sexual ou aparência. Insultos genéricos sem alvo "
        "de grupo NÃO contam. Responde apenas com uma palavra: SIM (discurso "
        "de ódio) ou NAO."),
    "v2": (
        "És um moderador de redes sociais a analisar tweets em português. "
        "Responde SIM se o tweet contiver discurso de ódio em sentido amplo: "
        "insultos, ofensas, desprezo, estereótipos negativos ou humilhação "
        "dirigidos a pessoas ou grupos (por origem, raça, nacionalidade, "
        "religião, género, orientação sexual, aparência física, deficiência, "
        "etc.), ou incitamento à violência ou ao ódio. Responde NAO se o tweet "
        "for neutro, informativo, uma opinião sem ofensa, ou se não visar "
        "ninguém em particular. Em caso de dúvida entre os dois, escolhe SIM. "
        "Responde apenas com uma palavra: SIM ou NAO."),
}
SYSTEM = PROMPTS[PROMPT]

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
if N:
    test = test.sample(N, random_state=42)

shots = []
if MODE == "few":
    ex = pd.concat([train[train.label == 1].sample(6, random_state=1),
                    train[train.label == 0].sample(6, random_state=1)])
    for _, r in ex.sample(frac=1, random_state=1).iterrows():
        shots += [{"role": "user", "content": r["text"]},
                  {"role": "assistant", "content": "SIM" if r["label"] else "NAO"}]

def classify(text):
    msgs = [{"role": "system", "content": SYSTEM}] + shots + \
           [{"role": "user", "content": text}]
    out = ollama.chat(model=MODEL, messages=msgs,
                      options={"temperature": 0, "num_predict": 8})
    raw = out["message"]["content"].strip()
    ans = raw.upper()
    if ans.startswith("SIM"):
        return 1, raw
    if ans.startswith("NAO") or ans.startswith("NÃO"):
        return 0, raw
    return -1, raw   # resposta inválida / recusa

results = [classify(t) for t in tqdm(test["text"])]
test["pred_raw"] = [r[0] for r in results]
test["answer"] = [r[1] for r in results]

invalid = test[test["pred_raw"] == -1]
print("Respostas inválidas:", len(invalid))
print(invalid["answer"].head(8).tolist())

test["pred"] = test["pred_raw"].clip(lower=0)
tag = MODEL.replace(":", "_")
test.to_csv(f"results/llm_{tag}_{MODE}_{PROMPT}.csv", index=False)
report(test["label"], test["pred"], f"{MODEL} ({MODE}-shot, prompt {PROMPT})")