import os
import re
import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def clean_generated(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="outputs/dataset_train.csv")
    ap.add_argument("--gen_dir", default="outputs/gpt2_rumor_generator_fast")
    ap.add_argument("--out_csv", default="outputs/dataset_train_aug_fast.csv")

# Generate 3000 new data
    ap.add_argument("--n_new", type=int, default=3000)        
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.9)

    ap.add_argument("--batch_prompts", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(root, args.train_csv)
    gen_dir = os.path.join(root, args.gen_dir)
    out_path = os.path.join(root, args.out_csv)

    if not os.path.exists(train_path):
        raise FileNotFoundError(train_path)
    if not os.path.exists(gen_dir):
        raise FileNotFoundError(gen_dir)

    df = pd.read_csv(train_path)

    if "topic" in df.columns and df["topic"].notna().any():
        topics = df["topic"].fillna("").astype(str).unique().tolist()
        topics = [t for t in topics if t.strip() != ""]
    else:
        topics = []

    if not topics:
        topics = ["rumor"]

    base_texts = set(df["text"].astype(str).tolist())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(gen_dir)
    tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(gen_dir).to(device)
    mdl.eval()

    new_rows = []
    made = 0
    topic_idx = 0

    while made < args.n_new:
        prompts = []
        prompt_topics = []
        for _ in range(args.batch_prompts):
            t = topics[topic_idx % len(topics)]
            topic_idx += 1
            prompts.append(f"#{t} ")
            prompt_topics.append(t)

        enc = tok(prompts, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            out = mdl.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=1,
                pad_token_id=tok.eos_token_id,
            )

        decoded = tok.batch_decode(out, skip_special_tokens=True)

        for s, t in zip(decoded, prompt_topics):
            s = clean_generated(s)
            s = re.sub(r"^#\w+\s+", "", s).strip()

            if len(s) < 20:
                continue
            if len(s) > 400:
                s = s[:400].strip()

            if s in base_texts:
                continue

            new_rows.append({"text": s, "label": 1, "topic": t})
            base_texts.add(s)
            made += 1
            if made >= args.n_new:
                break

        if made % 500 == 0 and made > 0:
            print(f"Generated: {made}/{args.n_new}")

    df_new = pd.DataFrame(new_rows)
    df_aug = pd.concat([df[["text", "label", "topic"]], df_new], ignore_index=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_aug.to_csv(out_path, index=False, encoding="utf-8")

    print(f"Saved augmented train to: {out_path}")
    print(f"Original train: {len(df)} | Added: {len(df_new)} | Total: {len(df_aug)}")


if __name__ == "__main__":
    main()
