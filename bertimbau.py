import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from tqdm import tqdm
from evaluate import report

MODEL = "neuralmind/bert-base-portuguese-cased"
EPOCHS, BS, LR, MAXLEN, SEED = 4, 16, 2e-5, 96, 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", device)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
tr, val = train_test_split(train, test_size=0.1, stratify=train["label"],
                           random_state=SEED)

tok = AutoTokenizer.from_pretrained(MODEL)

def make_loader(df, shuffle):
    enc = tok(df["text"].tolist(), truncation=True, max_length=MAXLEN,
              padding=True, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"],
                       torch.tensor(df["label"].values))
    return DataLoader(ds, batch_size=BS, shuffle=shuffle)

tr_loader = make_loader(tr, True)
val_loader = make_loader(val, False)
test_loader = make_loader(test, False)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=2).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

counts = np.bincount(tr["label"].values)
weights = torch.tensor(len(tr) / (2 * counts), dtype=torch.float).to(device)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

def predict(loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for ids, mask, _ in loader:
            logits = model(input_ids=ids.to(device),
                           attention_mask=mask.to(device)).logits
            preds += logits.argmax(-1).cpu().tolist()
    return preds

best_f1, best_test_preds = -1, None
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0
    for ids, mask, y in tqdm(tr_loader, desc=f"Época {epoch}/{EPOCHS}"):
        opt.zero_grad()
        logits = model(input_ids=ids.to(device),
                       attention_mask=mask.to(device)).logits
        loss = loss_fn(logits, y.to(device))
        loss.backward()
        opt.step()
        total += loss.item()
    val_preds = predict(val_loader)
    f1 = f1_score(val["label"], val_preds, average="macro")
    print(f"Época {epoch}: loss={total/len(tr_loader):.4f}  val macro-F1={f1:.3f}")
    if f1 > best_f1:
        best_f1 = f1
        best_test_preds = predict(test_loader)
        print("  -> melhor época até agora, previsões de teste guardadas")

test["pred"] = best_test_preds
test.to_csv("results/bertimbau.csv", index=False)
report(test["label"], test["pred"], "BERTimbau fine-tuned")