\# P0.7 Findings (Real Data Feasibility)



\## Banking77 (K=77)

\- \*\*Setup:\*\* DeBERTa-v3-base, seed 0, U-pool = 1,000 examples, row bootstrap (pre-A-004).

\- \*\*Result:\*\* NO-GO (Not Certifiable) across all cost matrices (C0, C1, C2) and shift levels (TVD 0.0, 0.2, 0.4).

\- \*\*Reason:\*\* The shift estimation error (`eps\_hat`) is extremely high (\~0.70) due to the sparse U-pool (\~13 examples/class for K=77). This makes the budget \\(r' = r^\* - B\\beta\_\\tau - \\kappa\\hat{\\varepsilon}\\) negative before even applying the Empirical Bernstein bound.

\- \*\*Conclusion:\*\* This empirically confirms the synthetic Phase 0 prediction (A-005). K=77 is structurally not certifiable with a 1,000-example U-pool. The bottleneck is shift estimation, not the concentration bound. The method requires class grouping or a much larger U-pool for large K.

