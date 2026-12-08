# -*- coding: utf-8 -*-
import os, sys, math, time, random
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CUR_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

import stage1_abd_nsga2 as m2
import stage1_budget_repair_experiments as db

def mcnemar_exact(ref_hits, cur_hits):
    b = sum(1 for r, c in zip(ref_hits, cur_hits) if r >= 0.5 and c < 0.5)
    c_ = sum(1 for r, c in zip(ref_hits, cur_hits) if r < 0.5 and c >= 0.5)
    n_disc = b + c_
    if n_disc == 0:
        return 1.0, b, c_
    k = min(b, c_)
    p = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0 ** n_disc))
    return float(p), b, c_

def main():
    dist_mat = m2.DEFAULT_DIST_MAT
    pop_data = m2.DEFAULT_POP_DATA
    demand_data = m2.DEFAULT_DAILY_DEMAND

    N_RUNS = 25
    POP_SIZE = m2.POP_SIZE
    MAX_ITER = m2.MAX_ITER
    SEEDS = [42 + 7 * i for i in range(N_RUNS)]
    HV_MAX = db.TRUE_HV_MAX

    rows = []
    res_map = {"NSGA-II": [], "ABD-NSGA-II": []}

    for seed in SEEDS:
        r_std = db.run_nsga2(dist_mat, pop_data, demand_data,
                             init_mode="uniform", repair_mode="none",
                             pop_size=POP_SIZE, max_iter=MAX_ITER, max_fes=None, seed=seed)
        r_abd = db.run_nsga2(dist_mat, pop_data, demand_data,
                             init_mode="budget_aware", repair_mode="adaptive",
                             pop_size=POP_SIZE, max_iter=MAX_ITER, max_fes=None, seed=seed)

        for label, r in [("NSGA-II", r_std), ("ABD-NSGA-II", r_abd)]:
            hv_attained = 1 if abs(r["hv_0"] - HV_MAX) <= 1e-6 else 0
            rec = {
                "model": label,
                "seed": seed,
                "hv_0": r["hv_0"],
                "hv_attained": hv_attained,
                "pareto_solutions": r["unique_pf_cnt"],
                "runtime_s": r["runtime"],
                "fe_count": r["fe_count"],
                "hit_both": int(r["hit_both"]),
            }
            res_map[label].append(rec)
            rows.append(rec)

    df_raw = pd.DataFrame(rows)
    out_csv = os.path.join(CUR_DIR, "Stage1_Table4_Raw_Seeds.csv")
    df_raw.to_csv(out_csv, index=False)

    print(f"TRUE_HV_MAX = {HV_MAX:.6f} | POP_SIZE = {POP_SIZE} | MAX_ITER = {MAX_ITER} | N_RUNS = {N_RUNS} | SEEDS = {SEEDS[0]}..{SEEDS[-1]}")
    for label in ["NSGA-II", "ABD-NSGA-II"]:
        recs = res_map[label]
        hvs = [x["hv_0"] for x in recs]
        atts = [x["hv_attained"] * 100.0 for x in recs]
        pfs = [x["pareto_solutions"] for x in recs]
        rts = [x["runtime_s"] for x in recs]
        print(f"{label:12s} | HV = {np.mean(hvs):.4f} +- {np.std(hvs, ddof=1):.4f} "
              f"| HV_attain = {np.mean(atts):.1f}% ({int(sum(x['hv_attained'] for x in recs))}/{N_RUNS}) "
              f"| PF_size = {np.mean(pfs):.2f} +- {np.std(pfs, ddof=1):.2f} "
              f"| Runtime = {np.mean(rts):.2f} +- {np.std(rts, ddof=1):.2f} s")


    hvs_std = [x["hv_0"] for x in res_map["NSGA-II"]]
    hvs_abd = [x["hv_0"] for x in res_map["ABD-NSGA-II"]]
    pfs_std = [x["pareto_solutions"] for x in res_map["NSGA-II"]]
    pfs_abd = [x["pareto_solutions"] for x in res_map["ABD-NSGA-II"]]
    rts_std = [x["runtime_s"] for x in res_map["NSGA-II"]]
    rts_abd = [x["runtime_s"] for x in res_map["ABD-NSGA-II"]]
    att_std = [x["hv_attained"] for x in res_map["NSGA-II"]]
    att_abd = [x["hv_attained"] for x in res_map["ABD-NSGA-II"]]

    _, p_hv = wilcoxon(hvs_std, hvs_abd, zero_method="wilcox", correction=True)
    p_pf = 1.0 if all(a == b for a, b in zip(pfs_std, pfs_abd)) else \
    wilcoxon(pfs_std, pfs_abd, zero_method="wilcox", correction=True)[1]
    _, p_rt = wilcoxon(rts_std, rts_abd, zero_method="wilcox", correction=True)
    p_att, b_att, c_att = mcnemar_exact(att_std, att_abd)
    print(f"Paired Wilcoxon: HV p = {p_hv:.3e}, PF_size p = {p_pf:.3e}, Runtime p = {p_rt:.3e}")
    print(f"Exact McNemar: HV_attainment p = {p_att:.3e} (b={b_att}, c={c_att})")

if __name__ == "__main__":
    main()
