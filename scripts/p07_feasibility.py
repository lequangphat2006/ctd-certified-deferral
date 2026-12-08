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
    
    dataset_name = "goemotions" if "goemotions" in logits_path else "banking77"
    with open(f"splits/{dataset_name}/split_ids.json") as f:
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
    H = np.arange(4) if dataset_name == "goemotions" else np.arange(8)
    
    Pcal = P_dw.mean(0)
    
    for cost in cost_matrices:
        print(f"\n--- Cost Matrix: {cost} ---")
        Lbar = P.build_cost(K, H, cost)
        
        for tvd in [0.0, 0.2, 0.4]:
            rng = np.random.default_rng(42)
            pi_t = P.target_prior(Pcal, tvd, "random", H, rng)
            w_true = pi_t / Pcal
            
            # 1. Lấy mẫu lại U_pool (GIẢ LẬP U-POOL LỚN 5000 MẪU)
            U_POOL_SIZE = 5000  # Tăng từ 1000 lên 5000 để thấy phép màu
            u_indices = []
            for c in range(K):
                idx_c = np.where(y_tgt == c)[0]
                n_c = int(pi_t[c] * U_POOL_SIZE)
                if len(idx_c) > 0 and n_c > 0:
                    chosen = rng.choice(idx_c, size=n_c, replace=True) # Lấy có hoàn lại
                    u_indices.extend(chosen)
            u_indices = np.array(u_indices)
            if len(u_indices) == 0:
                continue
                
            P_utgt_shifted = P_utgt[u_indices]
            
            # 2. Ước lượng w_hat trên U_pool đã bị shift
            w_hat = P.mlls(P_utgt_shifted, Pcal)
            
            # 3. Tính R_oracle và r*
            Pt_o = P.norm_rows(P_dgrid * w_true)
            ell = P.bayes_realized_loss(Pt_o, Lbar, y_dgrid, kmax=5)
            R_or = float((w_true[y_dgrid] * ell).mean())
            # Quy tắc dự phòng theo SPEC.md (A-007): r* = R_oracle + gamma * (c_d - R_oracle)
            r_star = R_or + 0.5 * (0.2 - R_or)
            
            eps_true = float(np.abs(Pcal * w_hat - pi_t).sum())
            
            # 4. Tính eps_hat trên U_pool đã bị shift
            eps_hat = P.eps_boot(P_dw, P_utgt_shifted, Pcal, w_hat, n_boot=50, delta_eps=0.04, rng=rng)
            
            print(f"  TVD {tvd:.1f} | R_oracle: {R_or:.4f} | r*: {r_star:.4f} | eps_true: {eps_true:.4f} | eps_hat: {eps_hat:.4f}")
            
            if r_star >= 0.2:
                print("    -> DROPPED (r* >= c_d)")
                continue
                
            res = P.run_cert(P_dgrid, y_dgrid, P_dcert, y_dcert, w_hat, Pcal, eps_hat, "adapt", Lbar, r_star, kmax=5, K=K)
            
            nc_status = "CERTIFIED" if res["certified"] else "NOT CERTIFIABLE (NC)"
            print(f"    -> {nc_status}")
            if res["certified"]:
                # Lấy defer rate từ cấu hình đã chọn (res['q'] là ngưỡng q tốt nhất)
                # Dùng chính mảng defer trong kết quả trả về (nếu có) hoặc tính lại
                defer_rate = res.get('defer_rate', None)
                if defer_rate is None:
                    print(f"       Selected (tau, lam) = {res['sel']}")
                else:
                    print(f"       Selected (tau, lam) = {res['sel']}, Defer rate = {defer_rate:.4f}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", type=str, default="logits/goemotions/deberta-v3-base/seed0.npz")
    args = parser.parse_args()
    run_p07(args.logits)