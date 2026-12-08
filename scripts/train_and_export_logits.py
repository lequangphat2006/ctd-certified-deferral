import os
import json
import argparse
import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, 
                          Trainer, TrainingArguments, DataCollatorWithPadding)
from sklearn.metrics import accuracy_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="banking77")
    parser.add_argument("--model", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.dataset == "banking77":
        ds = load_dataset("PolyAI/banking77")
        all_texts = list(ds["train"]["text"]) + list(ds["test"]["text"])
        all_labels = list(ds["train"]["label"]) + list(ds["test"]["label"])
        all_ids = [f"b77_{i}" for i in range(len(all_texts))]
        K = 77
    elif args.dataset == "goemotions":
        ds = load_dataset("google-research-datasets/go_emotions", "simplified")
        all_texts, all_labels, all_ids = [], [], []
        for split in ["train", "validation", "test"]:
            for i, (txt, labs) in enumerate(zip(list(ds[split]["text"]), list(ds[split]["labels"]))):
                if len(labs) == 1:
                    all_texts.append(txt)
                    all_labels.append(labs[0])
                    all_ids.append(f"ge_{split}_{i}")
        K = 28
    else:
        raise ValueError("Dataset not supported")

    with open(f"splits/{args.dataset}/split_ids.json") as f:
        splits = json.load(f)

    id2idx = {id_str: i for i, id_str in enumerate(all_ids)}

    def get_subset(ids):
        idxs = [id2idx[id_str] for id_str in ids]
        return Dataset.from_dict({
            "text": [all_texts[i] for i in idxs],
            "label": [all_labels[i] for i in idxs]
        })

    train_ds = get_subset(splits["Train"])
    val_ds = get_subset(splits["Train_val"])
    dw_ds = get_subset(splits["D_w"])
    dgrid_ds = get_subset(splits["D_grid"])
    dcert_ds = get_subset(splits["D_cert"])
    eval_ds = get_subset(splits["Eval"])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=64)

    train_ds = train_ds.map(tokenize_fn, batched=True)
    val_ds = val_ds.map(tokenize_fn, batched=True)
    dw_ds = dw_ds.map(tokenize_fn, batched=True)
    dgrid_ds = dgrid_ds.map(tokenize_fn, batched=True)
    dcert_ds = dcert_ds.map(tokenize_fn, batched=True)
    eval_ds = eval_ds.map(tokenize_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=K)
    
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    
    training_args = TrainingArguments(
        output_dir=f"./checkpoints/{args.dataset}_{args.seed}",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=True,
        seed=args.seed,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    def get_logits(dataset):
        preds = trainer.predict(dataset)
        return preds.predictions, np.array(dataset["label"])

    print("Extracting logits...")
    logits_dw, y_dw = get_logits(dw_ds)
    logits_dgrid, y_dgrid = get_logits(dgrid_ds)
    logits_dcert, y_dcert = get_logits(dcert_ds)
    logits_eval, y_eval = get_logits(eval_ds)

    logits_src = np.concatenate([logits_dw, logits_dgrid, logits_dcert], axis=0)
    y_src = np.concatenate([y_dw, y_dgrid, y_dcert], axis=0)
    ids_src = np.array(splits["D_w"] + splits["D_grid"] + splits["D_cert"])

    u_ds = get_subset(splits["U_pool"])
    u_ds = u_ds.map(tokenize_fn, batched=True)
    logits_u, y_u = get_logits(u_ds)

    out_dir = f"logits/{args.dataset}/{args.model.split('/')[-1]}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/seed{args.seed}.npz"
    
    np.savez_compressed(
        out_path,
        logits_src=logits_src.astype(np.float32),
        y_src=y_src,
        ids_src=ids_src,
        logits_tgt=logits_u.astype(np.float32),
        y_tgt=y_u,
        ids_tgt=np.array(splits["U_pool"]),
        logits_eval=logits_eval.astype(np.float32),
        y_eval=y_eval
    )
    print(f"Saved logits to {out_path}")

if __name__ == "__main__":
    main()