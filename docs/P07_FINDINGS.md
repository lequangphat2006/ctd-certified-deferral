# P0.7 Findings (Real Data Feasibility)

## 1. Banking77 (K=77) - The Negative Result
- **Setup:** DeBERTa-v3-base, seed 0, U-pool = 1,000 examples.
- **Result:** NO-GO (Not Certifiable) across all cost matrices and shift levels.
- **Reason:** `eps_hat` is extremely high (~0.70) due to the sparse U-pool (~13 examples/class). The budget \(r'\) is negative before even applying the EB bound.
- **Conclusion:** K=77 is structurally not certifiable with a 1,000-example pool. The bottleneck is shift estimation, not the concentration bound.

## 2. GoEmotions (K=7) - Feasibility Map
- **Setup:** DeBERTa-v3-base, seed 0.
- **Result with U-pool = 1,000:** NO-GO for all settings. The budget is eaten by \(\kappa \hat{\varepsilon}\) and the EB width on real NLP data.
- **Result with U-pool = 5,000 (Sensitivity Analysis):** **CERTIFIED** under Cost Matrix C2 (rho=10) at TVD=0.0, with selected hyperparameters \((\tau, \lambda) = (3.0, 1.0)\). 
- **Conclusion:** This empirically validates Proposition 2. When the unlabeled pool is large enough, \(\hat{\varepsilon}\) decreases (from 0.167 to 0.090), the budget \(r'\) becomes positive, and finite-sample risk control becomes feasible.

## 3. GoEmotions (K=7) - 10-Seed Robustness Evaluation (U-pool = 5,000)
- **Setup:** DeBERTa-v3-base, 10 independent seeds (0 through 9), U-pool = 5,000 examples.
- **Result at TVD = 0.0 (No Shift):**
  - **C0 (Symmetric):** 0/10 seeds certified.
  - **C1 (Asymmetric rho=3):** 2/10 seeds certified (seed 6 and seed 8).
  - **C2 (Asymmetric rho=10):** **10/10 seeds certified**. The selected hyperparameters were consistently \((\tau, \lambda) = (3.0, 0.5)\) or \((3.0, 1.0)\).
- **Result under Label Shift (TVD = 0.2 and 0.4):** 0/10 seeds certified across all cost matrices. The shift estimation error (\(\hat{\varepsilon}\)) grows too large, exceeding the available risk budget.
- **Conclusion:** 
  1. **Cost Asymmetry Reduces Variance:** Under C2, the policy heavily penalizes high-risk errors, pushing ambiguous samples to "Defer". This reduces the variance of the weighted loss \(Z\), which significantly tightens the Empirical Bernstein bound. Consequently, the budget \(r'\) becomes large enough to certify the policy in all 10 seeds.
  2. **Shift is the Ultimate Bottleneck:** Even with a large U-pool (5,000), if the label shift is strong (TVD $\ge$ 0.2), the error from MLLS estimation (\(\hat{\varepsilon}\)) consumes the entire budget, making certification impossible. This confirms that the shift estimation error is the primary limiting factor for real-world deployment.