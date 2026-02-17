import os
import math
import argparse
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    GPT2Model,
    get_linear_schedule_with_warmup,
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextClsDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"text": self.texts[idx], "label": self.labels[idx]}


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch):
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }
    return collate


class GPT2LastTokenClassifier(nn.Module):
    def __init__(self, base_model: str = "gpt2", num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gpt2 = GPT2Model.from_pretrained(base_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.gpt2.config.n_embd, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.gpt2(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state  # [B, T, H]

        last_idx = attention_mask.sum(dim=1) - 1  # [B]
        pooled = last_hidden[torch.arange(last_hidden.size(0)), last_idx]  # [B, H]

        logits = self.classifier(self.dropout(pooled))  # [B, 2]
        return logits


# Metrics
def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    return compute_metrics(all_labels, all_preds)

# Train
def train(args):
    set_seed(args.seed)

    root = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(root, args.train_csv)
    val_path = os.path.join(root, args.val_csv)
    test_path = os.path.join(root, args.test_csv)

    for p in [train_path, val_path, test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"File not found: {p}")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    for name, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
        if "text" not in df.columns or "label" not in df.columns:
            raise ValueError(f"{name} csv must contain columns: text, label")
        df["label"] = df["label"].astype(int)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    train_ds = TextClsDataset(df_train)
    val_ds = TextClsDataset(df_val)
    test_ds = TextClsDataset(df_test)

    collate_fn = make_collate_fn(tokenizer, args.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = GPT2LastTokenClassifier(base_model=args.model_name, num_labels=2, dropout=args.dropout)
    model.to(device)

    if args.use_class_weights:
        y = df_train["label"].values
        c0 = (y == 0).sum()
        c1 = (y == 1).sum()
        w0 = (c0 + c1) / (2.0 * c0)
        w1 = (c0 + c1) / (2.0 * c1)
        class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
        print(f"Class weights: w0={w0:.3f}, w1={w1:.3f}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16 and device.type == "cuda")

    os.makedirs(args.out_dir, exist_ok=True)

    best_val_f1 = -1.0
    best_path = os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=args.fp16 and device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()

            if step % args.log_every == 0:
                avg_loss = running_loss / args.log_every
                running_loss = 0.0
                print(f"Epoch {epoch}/{args.epochs} | step {step}/{len(train_loader)} | loss {avg_loss:.4f}")

        val_metrics = evaluate(model, val_loader, device)
        print(f"\nEpoch {epoch} VAL  : {val_metrics}")

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({"model_state": model.state_dict(), "args": vars(args)}, best_path)
            print(f"Saved best model to: {best_path} (val_f1={best_val_f1:.4f})")

        print("-" * 60)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, device)
    print(f"\nBEST TEST: {test_metrics}")

    meta_path = os.path.join(args.out_dir, "run_info.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"model_name={args.model_name}\n")
        f.write(f"max_length={args.max_length}\n")
        f.write(f"best_val_f1={best_val_f1}\n")
        f.write(f"test_metrics={test_metrics}\n")
    print(f"Saved run info to: {meta_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="gpt2")  
    ap.add_argument("--train_csv", default="outputs/dataset_train.csv")
    ap.add_argument("--val_csv", default="outputs/dataset_val.csv")
    ap.add_argument("--test_csv", default="outputs/dataset_test.csv")

    ap.add_argument("--out_dir", default="outputs/run_gpt2_baseline")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=32)

    ap.add_argument("--epochs", type=int, default=5) 
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.06)

    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--use_class_weights", action="store_true")

    ap.add_argument("--log_every", type=int, default=200)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
