import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ctd import phase0 as P

def calibrate_temperature(logits, y):
    logits_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    def nll_loss(temp):
        if temp <= 0: return 1e9
        return F.cross_entropy(logits_t / temp, y_t).item()
    res = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method='bounded')
    return res.x

def apply_softmax(logits, temp=1.0):
    logits_t = torch.tensor(logits, dtype=torch.float32)
    return F.softmax(logits_t / temp, dim=-1).numpy()

def run_p07(logits_path, cost_matrices=["C0", "C1", "C2"]):
    print(f"Loading logits from {logits_path}...")
    data = np.load(logits_path)
    logits_src, y_src, ids_src = data["logits_src"], data["y_src"], data["ids_src"]
    logits_tgt, y_tgt = data["logits_tgt"], data["y_tgt"]
    
    with open(f"splits/banking77/split_ids.json") as f:
        splits = json.load(f)
        
    idx_dw = [i for i, id_str in enumerate(ids_src) if id_str in splits["D_w"]]
    idx_dgrid = [i for i, id_str in enumerate(ids_src) if id_str in splits["D_grid"]]
    idx_dcert = [i for i, id_str in enumerate(ids_src) if id_str in splits["D_cert"]]
    
    print("Calibrating temperature on D_w...")
    temp = calibrate_temperature(logits_src[idx_dw], y_src[idx_dw])
    print(f"Optimal Temperature: {temp:.3f}")
    
    P_dw = apply_softmax(logits_src[idx_dw], temp)
    P_dgrid = apply_softmax(logits_src[idx_dgrid], temp)
    P_dcert = apply_softmax(logits_src[idx_dcert], temp)
    P_utgt = apply_softmax(logits_tgt, temp)
    
    y_dgrid, y_dcert = y_src[idx_dgrid], y_src[idx_dcert]
    K = P_dw.shape[1]
    H = np.arange(8) # Tạm dùng 8 class đầu làm high-risk
    
    Pcal = P_dw.mean(0)
    w_hat = P.mlls(P_utgt, Pcal)
    
    for cost in cost_matrices:
        print(f"\n--- Cost Matrix: {cost} ---")
        Lbar = P.build_cost(K, H, cost)
        
        for tvd in [0.0, 0.2, 0.4]:
            rng = np.random.default_rng(42)
            pi_t = P.target_prior(Pcal, tvd, "random", H, rng)
            w_true = pi_t / Pcal
            
            # 1. Tính R_oracle (dùng Bayes plug-in với w thật)
            Pt_o = P.norm_rows(P_dgrid * w_true)
            ell = P.bayes_realized_loss(Pt_o, Lbar, y_dgrid, kmax=5)
            R_or = float((w_true[y_dgrid] * ell).mean())
            r_star = R_or + 0.5 * (0.2 - R_or) # Quy tắc gamma=0.5
            
            # 2. Ước lượng eps_hat bằng row bootstrap (nhanh)
            eps_hat = P.eps_boot(P_dw, P_utgt, Pcal, w_hat, n_boot=50, delta_eps=0.04, rng=rng)
            
            print(f"  TVD {tvd:.1f} | R_oracle: {R_or:.4f} | r*: {r_star:.4f} | eps_hat: {eps_hat:.4f}")
            
            # 3. Chạy chứng nhận
            res = P.run_cert(P_dgrid, y_dgrid, P_dcert, y_dcert, w_hat, Pcal, eps_hat, "adapt", Lbar, r_star, kmax=5, K=K)
            
            nc_status = "CERTIFIED" if res["certified"] else "NOT CERTIFIABLE (NC)"
            print(f"    -> {nc_status}")
            if res["certified"]:
                print(f"       Selected (tau, lam) = {res['sel']}, Defer rate = {res['drate'].min():.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", type=str, default="logits/banking77/deberta-v3-base/seed0.npz")
    args = parser.parse_args()
    run_p07(args.logits)