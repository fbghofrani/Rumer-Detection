import os
import argparse
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="outputs/dataset_train.csv")
    ap.add_argument("--out_dir", default="outputs/gpt2_rumor_generator_fast")
    ap.add_argument("--model_name", default="gpt2")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--max_samples", type=int, default=20000)  
    ap.add_argument("--epochs", type=int, default=1)         
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(root, args.train_csv)
    out_dir = os.path.join(root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(train_path)
    df = df[df["label"] == 1].copy()
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str)

    if len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=args.seed).reset_index(drop=True)

    if "topic" in df.columns:
        df["prompted"] = df.apply(lambda r: f"#{r['topic']} {r['text']}", axis=1)
    else:
        df["prompted"] = df["text"]

    ds = Dataset.from_pandas(df[["prompted"]].rename(columns={"prompted":"text"}))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    def tok_fn(ex):
        return tokenizer(ex["text"], truncation=True, max_length=args.max_length)

    tok_ds = ds.map(tok_fn, batched=True, remove_columns=["text"])

    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    model.resize_token_embeddings(len(tokenizer))

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=out_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=100,
        save_steps=500,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_ds,
        data_collator=collator,
    )

    trainer.train()

    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)

    print(f"Saved generator to: {out_dir}")

if __name__ == "__main__":
    main()
