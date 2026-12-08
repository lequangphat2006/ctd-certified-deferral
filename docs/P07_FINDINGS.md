# P0.7 Findings (Real Data Feasibility)

## 1. Banking77 (K=77) - The Negative Result
- **Setup:** DeBERTa-v3-base, seed 0, U-pool = 1,000 examples.
- **Result:** NO-GO (Not Certifiable) across all cost matrices and shift levels.
- **Reason:** `eps_hat` is extremely high (~0.70) due to the sparse U-pool (~13 examples/class). The budget \(r'\) is negative before applying the EB bound.
- **Conclusion:** K=77 is structurally not certifiable with a 1,000-example pool. The bottleneck is shift estimation.

## 2. GoEmotions (K=7) - The Positive Result & Feasibility Map
- **Setup:** DeBERTa-v3-base, seed 0.
- **Result with U-pool = 1,000:** NO-GO for all settings. The budget is eaten by \(\kappa \hat{\varepsilon}\) and the EB width on real NLP data.
- **Result with U-pool = 5,000 (Sensitivity Analysis):** **CERTIFIED** under Cost Matrix C2 (rho=10) at TVD=0.0, with selected hyperparameters \((\tau, \lambda) = (3.0, 1.0)\). 
- **Conclusion:** This empirically validates Proposition 2. When the unlabeled pool is large enough, \(\hat{\varepsilon}\) decreases (from 0.167 to 0.090), the budget \(r'\) becomes positive, and finite-sample risk control becomes feasible. However, under strong label shift (TVD 0.2, 0.4), the shift estimation error again exceeds the budget, leading to NC.