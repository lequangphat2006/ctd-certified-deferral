import json
import os
import sys
import numpy as np
from collections import Counter
from datasets import load_dataset
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from p01_check_data import near_duplicate_groups

def get_banking77():
    ds = load_dataset("PolyAI/banking77")
    texts = list(ds["train"]["text"]) + list(ds["test"]["text"])
    labels = list(ds["train"]["label"]) + list(ds["test"]["label"])
    ids = [f"b77_{i}" for i in range(len(texts))]
    return {
        "train_pool": {"texts": texts[:10003], "labels": labels[:10003], "ids": ids[:10003]},
        "test_pool": {"texts": texts[10003:], "labels": labels[10003:], "ids": ids[10003:]}
    }

def get_goemotions():
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    texts, labels, ids = [], [], []
    for split in ["train", "validation", "test"]:
        split_texts = list(ds[split]["text"])
        split_labels = list(ds[split]["labels"])
        for i, (txt, labs) in enumerate(zip(split_texts, split_labels)):
            if len(labs) == 1:
                texts.append(txt)
                labels.append(labs[0])
                ids.append(f"ge_{split}_{i}")
                
    return {
        "holdout_pool": {"texts": texts[:7000], "labels": labels[:7000], "ids": ids[:7000]},
        "train_pool": {"texts": texts[7000:], "labels": labels[7000:], "ids": ids[7000:]},
        "test_pool": {"texts": texts[-3000:], "labels": labels[-3000:], "ids": ids[-3000:]}
    }

def get_newsgroups20():
    ds = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    texts, labels = list(ds.data), list(ds.target)
    ids = [f"ng_{i}" for i in range(len(texts))]
    indices = np.arange(len(texts))
    np.random.seed(42)
    np.random.shuffle(indices)
    train_idx = indices[:11314]
    test_idx = indices[11314:]
    def subset(idx):
        return {
            "texts": [texts[i] for i in idx],
            "labels": [labels[i] for i in idx],
            "ids": [ids[i] for i in idx]
        }
    return {"train_pool": subset(train_idx), "test_pool": subset(test_idx)}

def split_pool(pool, target_sizes):
    texts, labels, ids = pool["texts"], pool["labels"], pool["ids"]
    groups, _ = near_duplicate_groups(texts)
    min_class_count = min(Counter(labels).values())
    n_splits = min(100, min_class_count)
    if n_splits < 2: n_splits = 2
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.zeros(len(texts)), labels, groups))
    all_idx = []
    for _, test_idx in folds:
        all_idx.extend(test_idx)
    splits = {}
    offset = 0
    for k, target_size in target_sizes.items():
        splits[k] = [ids[i] for i in all_idx[offset:offset+target_size]]
        offset += target_size
    return splits

def main():
    output_dir = "splits"
    print("--- Processing Banking77 ---")
    b77 = get_banking77()
    b77_splits = split_pool(b77["train_pool"], {"Train": 5500, "Train_val": 500, "D_w": 1000, "D_grid": 1000, "D_cert": 2003})
    b77_splits.update(split_pool(b77["test_pool"], {"U_pool": 1000, "Eval": 2080}))
    os.makedirs(os.path.join(output_dir, "banking77"), exist_ok=True)
    with open(os.path.join(output_dir, "banking77", "split_ids.json"), "w") as f:
        json.dump(b77_splits, f, indent=1)
    
    print("--- Processing GoEmotions ---")
    ge = get_goemotions()
    ge_splits = split_pool(ge["holdout_pool"], {"D_w": 2000, "D_grid": 2000, "D_cert": 3000})
    n_train = len(ge["train_pool"]["ids"])
    n_val = int(n_train * 0.08)
    ge_splits.update(split_pool(ge["train_pool"], {"Train": n_train - n_val, "Train_val": n_val}))
    ge_splits.update(split_pool(ge["test_pool"], {"U_pool": 1000, "Eval": 2000}))
    
    os.makedirs(os.path.join(output_dir, "goemotions"), exist_ok=True)
    with open(os.path.join(output_dir, "goemotions", "split_ids.json"), "w") as f:
        json.dump(ge_splits, f, indent=1)
        
    print("--- Processing 20 Newsgroups ---")
    ng = get_newsgroups20()
    ng_splits = split_pool(ng["train_pool"], {"Train": 7700, "Train_val": 800, "D_w": 800, "D_grid": 800, "D_cert": 1214})
    ng_splits.update(split_pool(ng["test_pool"], {"U_pool": 2500, "Eval": 5032}))
    os.makedirs(os.path.join(output_dir, "newsgroups20"), exist_ok=True)
    with open(os.path.join(output_dir, "newsgroups20", "split_ids.json"), "w") as f:
        json.dump(ng_splits, f, indent=1)
        
    print("All splits generated successfully!")

if __name__ == "__main__":
    main()