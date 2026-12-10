r"""P0.4 / Phase 1 - fine-tune a transformer on Train, early-stop on Train_val, export logits.

Corrected relative to the earlier version (amendment A-006):
  * GoEmotions is trained with the K=7 Ekman label space (the earlier script used K=28 while the stored logits had K=7).
  * Ids and labels come from ctd.realdata.load_records, the same function that built the splits.
  * Training follows config v2.0: epochs 4 (GoEmotions) / 8 (Banking77), warm-up 0.1, linear schedule, weight decay 0.01,
    effective batch 32, checkpoint chosen by Train_val NLL, early stopping patience 2.
  * The Eval-pool logits are written to a SEPARATE file seedNN_eval.npz that P0.7 never opens.
  * A health check refuses to write logits if the model did not learn (Banking77 accuracy < 0.90, GoEmotions < 0.55)
    unless --force is given.
  * Output: logits/<dataset>/<model>/seedNN.npz, seedNN_eval.npz, seedNN.meta.json

Needs a GPU for sensible speed (Kaggle 2x T4: about 15-25 min per GoEmotions seed). Run on Kaggle, not on a laptop.

KAGGLE:   !python scripts/train_and_export_logits.py --dataset goemotions --seeds 0 1 2
WINDOWS (only if you have an NVIDIA GPU and `pip install torch transformers datasets accelerate`):
    python scripts\train_and_export_logits.py --dataset goemotions --seeds 0
  Resume-safe: a seed whose seedNN.npz already exists is skipped (use --overwrite to redo).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ctd import realdata as R  # noqa: E402

EPOCHS = {"goemotions": 4, "banking77": 8, "newsgroups20": 5}      # config v2.0 training.epochs
MAX_LEN = {"goemotions": 64, "banking77": 64, "newsgroups20": 256}
ACC_FLOOR = R.ACC_FLOOR


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def train_one(a, rec, splits, split_sha, seed):
    import torch
    import transformers
    from datasets import Dataset
    from sklearn.metrics import accuracy_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments)

    ds_name, model_name = a.dataset, a.model
    K = len(rec["class_names"])
    id2i = {s: i for i, s in enumerate(rec["ids"])}
    tok = AutoTokenizer.from_pretrained(model_name)

    def subset(ids):
        idx = [id2i[s] for s in ids]
        d = Dataset.from_dict({"text": [rec["texts"][i] for i in idx], "label": [int(rec["y"][i]) for i in idx]})
        return d.map(lambda e: tok(e["text"], truncation=True, max_length=MAX_LEN[ds_name]), batched=True)

    sets = {k: subset(splits[k]) for k in ("Train", "Train_val", "D_w", "D_grid", "D_cert", "U_pool", "Eval")}
    if "U_ext" in splits and len(splits["U_ext"]):
        sets["U_ext"] = subset(splits["U_ext"])

    # decide the dtype: fp16 AMP needs fp32 master weights
    fp16 = bool(torch.cuda.is_available() and not a.fp32)
    n_gpu = max(1, torch.cuda.device_count())
    per_dev = max(1, a.batch_size // n_gpu)             # keep the EFFECTIVE batch at a.batch_size (config: 32)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=K, dtype=torch.float32)
    except TypeError:                                  # older transformers
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=K, torch_dtype=torch.float32)
    model.float()

    def metrics(p):
        return {"accuracy": accuracy_score(p.label_ids, p.predictions.argmax(-1))}

    # transformers 5.x removed `warmup_ratio`; use an explicit step count (10% of all steps), valid in every version
    steps_per_epoch = -(-len(sets["Train"]) // (per_dev * n_gpu))
    warmup_steps = int(round(0.1 * steps_per_epoch * a.epochs))
    wanted = dict(
        output_dir=os.path.join(a.work_dir, f"{ds_name}_seed{seed}"), learning_rate=a.lr,
        per_device_train_batch_size=per_dev, per_device_eval_batch_size=128, num_train_epochs=a.epochs,
        weight_decay=0.01, warmup_steps=warmup_steps, lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, save_only_model=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        fp16=fp16, seed=seed, data_seed=seed, report_to="none", dataloader_num_workers=2)
    import dataclasses
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    dropped = sorted(k for k in wanted if k not in known)
    if dropped:
        print("WARNING: this transformers version has no TrainingArguments fields:", dropped, flush=True)
        if "eval_strategy" in dropped and "evaluation_strategy" in known:      # transformers < 4.41
            wanted["evaluation_strategy"] = wanted.pop("eval_strategy")
            dropped.remove("eval_strategy")
        essential = {"eval_strategy", "save_strategy", "load_best_model_at_end", "metric_for_best_model", "learning_rate",
                     "num_train_epochs", "per_device_train_batch_size", "fp16", "seed"}
        if essential & set(dropped):
            sys.exit(f"cannot train safely: missing essential TrainingArguments fields {sorted(essential & set(dropped))}")
    args = TrainingArguments(**{k: v for k, v in wanted.items() if k in known or k == "evaluation_strategy"})
    print(f"training: {len(sets['Train'])} rows, effective batch {per_dev * n_gpu}, warmup_steps {warmup_steps}, fp16={fp16}", flush=True)
    kw = dict(model=model, args=args, train_dataset=sets["Train"], eval_dataset=sets["Train_val"],
              data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
              callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    try:
        trainer = Trainer(processing_class=tok, **kw)      # transformers >= 4.46 / 5.x
    except TypeError:
        trainer = Trainer(tokenizer=tok, **kw)
    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0

    def predict(name):
        pr = trainer.predict(sets[name])
        lg = np.asarray(pr.predictions, dtype=np.float32)
        if not np.isfinite(lg).all():
            raise RuntimeError(f"non-finite logits on {name}: rerun with --fp32")
        return lg, np.array(sets[name]["label"])

    out = {k: predict(k) for k in sets}
    info = dict(train_seconds=train_secs, fp16=fp16, n_gpu=n_gpu, per_device_batch=per_dev,
                     best_metric=float(trainer.state.best_metric) if trainer.state.best_metric is not None else None,
                     best_checkpoint=str(trainer.state.best_model_checkpoint),
                     versions=dict(torch=torch.__version__, transformers=transformers.__version__))
    # free disk (Kaggle /kaggle/working is limited to ~20 GB; a failed seed 8 was caused by checkpoints piling up) and GPU memory
    import shutil
    shutil.rmtree(args.output_dir, ignore_errors=True)
    del trainer, model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="goemotions", choices=["goemotions", "banking77"])
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fp32", action="store_true", help="disable fp16 AMP (use if logits become NaN)")
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "logits"))
    ap.add_argument("--work-dir", default=os.path.join(ROOT, "checkpoints"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true", help="write logits even if the accuracy health check fails")
    a = ap.parse_args()
    a.epochs = a.epochs or EPOCHS[a.dataset]

    split_path = os.path.join(a.splits, a.dataset, "split_ids.json")
    meta_path = os.path.join(a.splits, a.dataset, "split_meta.json")
    if not os.path.exists(split_path):
        sys.exit(f"{split_path} not found. Run scripts/p02_make_splits.py first.")
    splits = json.load(open(split_path, encoding="utf-8"))
    smeta = json.load(open(meta_path, encoding="utf-8"))
    errs = R.verify_splits(splits, smeta, a.dataset)
    if errs:
        sys.exit("Refusing to train: split verification failed:\n  - " + "\n  - ".join(errs))
    split_sha = R.sha256_file(split_path)

    rec = R.load_records(a.dataset)
    known = set(rec["ids"])
    unknown = [i for k in splits for i in splits[k] if i not in known]
    if unknown:
        sys.exit(f"{len(unknown)} split ids are not in the dataset (e.g. {unknown[:3]}): the split file belongs to another dataset version")
    out_dir = os.path.join(a.out_root, a.dataset, a.model.split("/")[-1])
    os.makedirs(out_dir, exist_ok=True)

    for seed in a.seeds:
        path = os.path.join(out_dir, f"seed{seed}.npz")
        if os.path.exists(path) and not a.overwrite:
            print(f"seed {seed}: {path} exists, skipping (use --overwrite)")
            continue
        print(f"=== {a.dataset} {a.model} seed {seed} | epochs {a.epochs} lr {a.lr} ===", flush=True)
        out, info = train_one(a, rec, splits, split_sha, seed)

        lg_src = np.concatenate([out[k][0] for k in ("D_w", "D_grid", "D_cert")])
        y_src = np.concatenate([out[k][1] for k in ("D_w", "D_grid", "D_cert")])
        ids_src = np.array(splits["D_w"] + splits["D_grid"] + splits["D_cert"])
        group_src = np.array([smeta["group"][s] for s in ids_src])
        acc_src = float((lg_src.argmax(1) == y_src).mean())
        acc_val = float((out["Train_val"][0].argmax(1) == out["Train_val"][1]).mean())
        floor = ACC_FLOOR.get(a.dataset)
        print(f"accuracy: Train_val {acc_val:.3f} | D_w+D_grid+D_cert {acc_src:.3f} | "
              f"U_pool {(out['U_pool'][0].argmax(1) == out['U_pool'][1]).mean():.3f}")
        if floor is not None and acc_src < floor and not a.force:
            sys.exit(f"HEALTH CHECK FAILED: accuracy {acc_src:.3f} < {floor}. Not writing logits "
                     f"(more epochs? --fp32? check the learning rate). Use --force to override.")

        arrays = dict(logits_src=lg_src, y_src=y_src, ids_src=ids_src, group_src=group_src,
                      logits_tgt=out["U_pool"][0], y_tgt=out["U_pool"][1], ids_tgt=np.array(splits["U_pool"]),
                      class_names=np.array(rec["class_names"]))
        if "U_ext" in out:
            arrays.update(logits_tgt_ext=out["U_ext"][0], y_tgt_ext=out["U_ext"][1], ids_tgt_ext=np.array(splits["U_ext"]))
        np.savez_compressed(path, **arrays)
        np.savez_compressed(os.path.join(out_dir, f"seed{seed}_eval.npz"), logits_eval=out["Eval"][0],
                            y_eval=out["Eval"][1], ids_eval=np.array(splits["Eval"]))
        meta = dict(dataset=a.dataset, model=a.model, seed=seed, K=len(rec["class_names"]), epochs=a.epochs, lr=a.lr,
                    batch_size=a.batch_size, max_len=MAX_LEN[a.dataset], split_sha256=split_sha,
                    git_commit=git_commit(), acc_src=acc_src, acc_train_val=acc_val, class_names=rec["class_names"],
                    created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info)
        with open(os.path.join(out_dir, f"seed{seed}.meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        print(f"saved {path} (+ _eval.npz, .meta.json)  [{info['train_seconds'] / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
