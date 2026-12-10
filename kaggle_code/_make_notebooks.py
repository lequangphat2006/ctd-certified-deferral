"""Regenerates the .ipynb files in this folder (so the logic lives in ONE place). Run:  python kaggle_code/_make_notebooks.py
Notebooks are thin: they only locate the project, set parameters and call the scripts in ../scripts."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

BOOT = '''# --- bootstrap: locate the project code (attached as a Kaggle Dataset) and work in /kaggle/working/ctd ---
import glob, os, shutil, subprocess, sys

WORK = "/kaggle/working/ctd"

def find_code():
    for p in glob.glob("/kaggle/input/**/src/ctd/phase0.py", recursive=True):
        return os.path.dirname(os.path.dirname(os.path.dirname(p)))
    raise SystemExit("Project code not found under /kaggle/input. Upload ctd-certified-deferral.zip as a Kaggle Dataset "
                     "and add it to this notebook (Add Input). See kaggle_code/README.md.")

if not os.path.exists(os.path.join(WORK, "src", "ctd", "phase0.py")):
    shutil.copytree(find_code(), WORK, dirs_exist_ok=True)
os.chdir(WORK)
sys.path.insert(0, os.path.join(WORK, "src"))
os.environ["PYTHONPATH"] = os.path.join(WORK, "src")
os.environ["PYTHONUTF8"] = "1"

def sh(cmd):
    """Run a shell command, stream its output into the notebook, stop the notebook if it fails."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"command failed with exit code {p.returncode}: {cmd}")

def restore_from_inputs(sub):
    """Copy 'logits' or 'splits' from an attached Kaggle input into WORK. Only folders that really hold data count
    (the code dataset itself contains empty placeholder folders with the same names)."""
    marker = {"logits": "seed*.npz", "splits": "split_ids.json"}[sub]
    found = False
    for p in glob.glob(f"/kaggle/input/**/{sub}", recursive=True):       # copy from ALL inputs that hold data (merge)
        if os.path.isdir(p) and glob.glob(os.path.join(p, "**", marker), recursive=True):
            shutil.copytree(p, os.path.join(WORK, sub), dirs_exist_ok=True)
            print("restored", sub, "from", p)
            found = True
    if not found:
        print("nothing to restore for", sub)
    return found

def pack(zip_name, *folders):
    """Zip folders of WORK into /kaggle/working/<zip_name>.zip (download it from the Output tab)."""
    tmp = "/kaggle/working/_pack"
    shutil.rmtree(tmp, ignore_errors=True)
    for f in folders:
        if os.path.exists(os.path.join(WORK, f)):
            shutil.copytree(os.path.join(WORK, f), os.path.join(tmp, f), dirs_exist_ok=True)
    out = shutil.make_archive(f"/kaggle/working/{zip_name}", "zip", tmp)
    print("packed ->", out)
'''


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


def write(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", name)


# ---------------------------------------------------------------- 00
write("00_setup_check.ipynb", [
    md("""# 00 - Kiểm tra môi trường Kaggle (chạy đầu tiên, 2 phút)
Mục tiêu: xác nhận GPU, internet, thư viện, và pipeline chạy được (unit test + smoke test trên dữ liệu **synthetic**).
Settings cần bật: **Accelerator = GPU T4 x2** (chỉ cần cho notebook 02/03), **Internet = On** (cần cho notebook 01/02/03)."""),
    code(BOOT),
    code('''import subprocess, urllib.request, importlib
print(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout or "no GPU visible")
for m in ("numpy", "scipy", "sklearn", "pandas", "yaml", "torch", "transformers", "datasets", "accelerate"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:<14}{getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m:<14}MISSING ({e})")
try:
    urllib.request.urlopen("https://huggingface.co", timeout=10)
    print("internet: OK (huggingface.co reachable)")
except Exception as e:
    print("internet: NOT reachable ->", e, "\\n   Turn Internet ON in the notebook settings (needs a phone-verified Kaggle account).")
try:
    import torch
    print("torch.cuda:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
except Exception:
    pass'''),
    code('sh("python -m unittest discover -s tests")'),
    code('sh("python scripts/p00_smoke_test.py --seeds 2 --n-boot 60")'),
    md("Nếu cả hai cell trên in `OK` và `SMOKE TEST PASS` thì có thể sang notebook 01."),
])

# ---------------------------------------------------------------- 01
write("01_data_and_splits.ipynb", [
    md("""# 01 - P0.1 + P0.2: kiểm tra dữ liệu và tạo split **không rò rỉ**
Chạy một lần. Kết quả: `splits/<dataset>/split_ids.json`, `split_meta.json`, `SHA256` và `data/manifests/data_manifest.json`.
Cuối notebook đóng gói thành `/kaggle/working/ctd_phase01_outputs.zip` -> tải về, giải nén vào thư mục dự án trên máy (giữ nguyên đường dẫn `splits\\...`).
**Cần Internet = On.**"""),
    code(BOOT),
    code('''DATASETS = ["goemotions"]      # thêm "banking77" nếu muốn chạy phần phụ (K=77)
RUN_P01 = True                 # P0.1: manifest (đếm lớp, near-duplicate). Mất vài phút với GoEmotions.'''),
    code('''if RUN_P01:
    sh("python scripts/p01_check_data.py --datasets " + " ".join(DATASETS) + " --out data/manifests/data_manifest.json")'''),
    code('sh("python scripts/p02_make_splits.py --datasets " + " ".join(DATASETS))'),
    md("### Kiểm tra rò rỉ (chính là phép kiểm tra trong nhận xét phản biện, nhưng chạy trên file split mới)"),
    code('''sh("python scripts/p02b_verify_splits.py --datasets " + " ".join(DATASETS))'''),
    code('''import json
for ds in DATASETS:
    s = json.load(open(f"splits/{ds}/split_ids.json"))
    tr = set(s["Train"]) | set(s["Train_val"])
    print(ds)
    for k in ("U_pool", "Eval", "U_ext", "D_w", "D_grid", "D_cert"):
        if k in s:
            print(f"  {k:<7} giao với Train/Train_val: {len(set(s[k]) & tr)} / {len(s[k])}   (phải là 0)")'''),
    code('pack("ctd_phase01_outputs", "splits", "data/manifests")'),
])


def train_nb(name, title, dataset, seeds_default, note):
    write(name, [
        md(f"""# {title}
{note}
Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Mỗi seed ghi `logits/{dataset}/deberta-v3-base/seedNN.npz`
(+ `seedNN_eval.npz` tách riêng cho Eval-pool, + `seedNN.meta.json`). Seed nào đã có file thì bị bỏ qua (chạy lại được sau khi bị ngắt)."""),
        code(BOOT),
        code(f'''DATASET = "{dataset}"
SEEDS = {seeds_default}     # lần đầu chỉ chạy [0] (bước P0.4: kiểm tra accuracy); sau đó đổi thành list(range(10))
MODEL = "microsoft/deberta-v3-base"
FP32 = False               # đổi True nếu logits ra NaN (chậm hơn)'''),
        code('''# nếu notebook trước đã sinh splits / logits và bạn gắn nó làm Input, khôi phục lại
restore_from_inputs("splits") if not os.path.exists("splits/" + DATASET + "/split_ids.json") else None
restore_from_inputs("logits")'''),
        code('''if not os.path.exists(f"splits/{DATASET}/split_ids.json"):
    sh(f"python scripts/p02_make_splits.py --datasets {DATASET}")
sh(f"python scripts/p02b_verify_splits.py --datasets {DATASET}")'''),
        code('''import torch
assert torch.cuda.is_available(), "No GPU: set Accelerator to GPU T4 x2 in the notebook settings"
print("GPUs:", torch.cuda.device_count())'''),
        code('''for s in SEEDS:
    sh("df -h /kaggle/working | tail -1")
    sh(f"python scripts/train_and_export_logits.py --dataset {DATASET} --model {MODEL} --seeds {s}" + (" --fp32" if FP32 else ""))'''),
        code('''import glob, json
for m in sorted(glob.glob(f"logits/{DATASET}/*/seed*.meta.json")):
    d = json.load(open(m))
    print(f"seed {d['seed']}: acc(D_*) {d['acc_src']:.3f} | acc(Train_val) {d['acc_train_val']:.3f} | {d['train_seconds']/60:.1f} min | fp16={d['fp16']}")'''),
        code('''# kiểm tra nhanh bằng P0.7 (CPU, 1 phút) - chỉ để xem logits hợp lệ, KHÔNG dùng làm kết quả chính
sh(f"python scripts/p07_feasibility.py --logits logits/{DATASET}/deberta-v3-base/seed{SEEDS[0]}.npz --n-boot 100 --no-probe --tvds 0.0 --rules gamma0.5 --out results/quicklook")'''),
        code(f'pack("ctd_logits_{dataset}", "logits", "splits")'),
        md("Tải `ctd_logits_" + dataset + ".zip` ở tab Output, giải nén vào thư mục dự án trên máy (cùng cấp với `src`, `scripts`)."),
    ])


train_nb("02_train_goemotions_k7.ipynb", "02 - P0.4 / Phase 1: huấn luyện DeBERTa-v3-base trên GoEmotions K=7 (Ekman)",
         "goemotions", "[0]", "Thời gian ước tính: khoảng 15-25 phút / seed trên 2xT4 (cần đo lại ở P0.3). 10 seed ~ 3-4 giờ; có thể chia thành nhiều lần chạy.")
train_nb("03_train_banking77.ipynb", "03 - (tùy chọn) Banking77 K=77: huấn luyện DeBERTa-v3-base",
         "banking77", "[0]", "Phần phụ. Bản cũ chỉ đạt accuracy 0.36 (chưa huấn luyện đủ) nên đã bị xóa; script mới dùng 8 epoch và từ chối ghi logits nếu accuracy < 0.90.")

# ---------------------------------------------------------------- 04
write("04_p07_feasibility.ipynb", [
    md("""# 04 - P0.7: bản đồ khả thi (feasibility map) trên logits thật
Chạy trên CPU (Internet không cần). **Không đọc Eval-pool.** Logits lấy từ notebook 02: gắn output của nó làm Input, hoặc upload `ctd_logits_goemotions.zip` thành Kaggle Dataset.
Cũng có thể chạy trực tiếp trên máy Windows (`scripts\\\\windows\\\\run.ps1 p07`) - nhanh tương đương."""),
    code(BOOT),
    code('''restore_from_inputs("splits")
restore_from_inputs("logits")
N_BOOT = 500
LOGITS_DIR = "logits/goemotions/deberta-v3-base"
import glob
print(sorted(glob.glob(LOGITS_DIR + "/seed*.npz")))'''),
    code('sh(f"python scripts/p07_feasibility.py --logits-dir {LOGITS_DIR} --n-boot {N_BOOT}")'),
    md("Đọc kết quả theo thứ tự: (1) sức khỏe mô hình (accuracy, temperature), (2) cột `A3`, (3) `CERT` so với `ORC`, (4) `med eps*` so với `med eps_hat`, (5) dòng `GATE`."),
    code('pack("ctd_p07_results", "results/p07")'),
    md("""### P0.7c - hiệu chỉnh hệ số eps_hat (đầu vào cho A-012; cần đủ 10 seed)
Quy tắc đã khóa trong A-011: m = max(1, q0.96 của eps_true/eps_raw). Không đọc Eval-pool."""),
    code('sh(f"python scripts/p07c_calibrate_eps.py --logits-dir {LOGITS_DIR} --n-boot {N_BOOT} --reps 5")'),
    code('pack("ctd_p07c_results", "results/p07c")'),
])

write("05_p07b_pool_sweep.ipynb", [
    md("""# 05 - P0.7b: quét kích thước U-pool (phân tích độ nhạy, A-009)
Chỉ dùng các dòng target **thật, khác nhau** (U_pool 1000 + U_ext). Không resample để làm phồng pool. Đây là *sensitivity analysis*, không phải kết quả chính."""),
    code(BOOT),
    code('''restore_from_inputs("splits")
restore_from_inputs("logits")'''),
    code('sh("python scripts/p07b_pool_sweep.py --logits-dir logits/goemotions/deberta-v3-base --sizes 1000 1500 2000 2590 --n-boot 200")'),
    code('pack("ctd_p07b_results", "results/p07b_pool_sweep")'),
])

write("06_phase2_eval_pool.ipynb", [
    md("""# 06 - Phase 2: đánh giá rủi ro thật trên Eval-pool (**MỞ Eval-pool**)
Chỉ chạy sau khi: (1) P0.7 chạy lại trên logits đã sửa, (2) đã ghi A-007/A-008 vào `AMENDMENTS.md`, (3) đã làm literature check thật và điền `docs/LITERATURE_CHECK.md`,
(4) `python scripts/p08_freeze.py --confirm` thành công. Script từ chối chạy nếu thiếu freeze hoặc nếu file bị sửa sau freeze. Mỗi lần mở được ghi vào `results/eval_pool_log.json`."""),
    code(BOOT),
    code('''OPEN_EVAL_POOL = False      # đổi True CHỈ khi các điều kiện trên đã xong
RULE = "gamma0.5"           # quy tắc r* đã khóa ở A-008
restore_from_inputs("splits"); restore_from_inputs("logits")'''),
    code('''assert OPEN_EVAL_POOL, "Eval-pool stays closed. Set OPEN_EVAL_POOL = True only after the freeze."
sh("python scripts/p08_freeze.py --check")
sh(f"python scripts/p2_baseline_comparison.py --open-eval-pool --rule {RULE}")'''),
    code('pack("ctd_phase2_results", "results/phase2", "results")'),
])
