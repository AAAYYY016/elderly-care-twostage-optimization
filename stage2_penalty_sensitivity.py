# -*- coding: utf-8 -*-
import os
import sys
import re
import time
import math
import random
import webbrowser
import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, FuncFormatter

CUR_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

try:
    m3 = __import__("stage2_im_apga")
except ModuleNotFoundError:
    raise ModuleNotFoundError(
        "Required module 'stage2_im_apga.py' not found in the current directory."
    )


CFG_BASE = m3.Config()
ASSIGNMENT = m3.determine_coverage(CFG_BASE)
N_GENES, BOUNDS = m3.initialize_bounds(CFG_BASE)
XL = np.array([b[0] for b in BOUNDS], dtype=float)
XU = np.array([b[1] for b in BOUNDS], dtype=float)

COMM_LIST = m3.COMMUNITIES
ST_LOCS = m3.STATION_LOCATIONS
ST_SIZES = m3.STATION_SIZES
COMM_ST_IDX = np.array([ST_LOCS.index(ASSIGNMENT[c]) for c in COMM_LIST])
COMM_S1 = np.array([m3.get_s1(m3.DISTANCE_MATRIX[c][ASSIGNMENT[c]]) for c in COMM_LIST])
COMM_POP = np.array([m3.ELDERLY_DATA[c]['total'] for c in COMM_LIST], dtype=float)
TOTAL_POP = float(np.sum(COMM_POP))

ETYPES = ['Independent', 'Semi-disabled', 'Disabled']
THEORY_PAID = np.zeros((10, 3, 5), dtype=float)
THEORY_EMERG_SUM = np.zeros((10, 1), dtype=float)
GROUP_LIMIT = np.zeros((10, 3), dtype=float)
for ci, c in enumerate(COMM_LIST):
    inc = m3.ELDERLY_DATA[c]['income']
    for ei, et in enumerate(ETYPES):
        nppl = m3.ELDERLY_DATA[c][et]
        th = m3.DEMAND_PER_CAPITA[et] * nppl
        THEORY_PAID[ci, ei] = th[:5]
        THEORY_EMERG_SUM[ci, 0] += round(th[5])
        GROUP_LIMIT[ci, ei] = inc * CFG_BASE.CONSUME_RATIO[et] * nppl

ST_COMM_MAT = np.zeros((3, 10), dtype=float)
for ci, si in enumerate(COMM_ST_IDX):
    ST_COMM_MAT[si, ci] = 1.0

ST_CAPS = np.array([m3.STATION_PARAMS[sz]['monthly_cap'] for sz in ST_SIZES], dtype=float)
ST_OP_COSTS = np.array([
    m3.STATION_PARAMS[sz]['annual_depreciation'] * 10000.0 + m3.STATION_PARAMS[sz]['daily_fixed'] * 365.0
    for sz in ST_SIZES
], dtype=float)
ST_SUB_CAPS = np.array([CFG_BASE.SUBSIDY_DAILY_CAP[sz] * 365.0 for sz in ST_SIZES], dtype=float)
BASE_P5 = m3.BASE_PRICE[:5]
DIR_COST6 = m3.DIRECT_COST
LOAD_FACTOR = float(getattr(CFG_BASE, "IN_STATION_LOAD_FACTOR", 0.87))


def eval_batch_unified(genes_mat: np.ndarray):


    P = genes_mat.shape[0]
    p_mat = genes_mat.reshape(P, 3, 5)
    comm_p = p_mat[:, COMM_ST_IDX, :]
    cost_theory = np.einsum('cej,pcj->pce', THEORY_PAID, comm_p)
    over_mask = cost_theory > (GROUP_LIMIT[None, :, :] + 1e-9)
    ratio = np.where(over_mask, GROUP_LIMIT[None, :, :] / np.maximum(cost_theory, 1e-12), 1.0)
    budget_paid = np.sum(np.rint(THEORY_PAID[None, :, :, :] * ratio[:, :, :, None]), axis=2)
    budget_emerg = np.broadcast_to(THEORY_EMERG_SUM[None, :, :], (P, 10, 1))
    d_budget = np.concatenate([budget_paid, budget_emerg], axis=2)
    comm_budget_tot = np.sum(d_budget, axis=2)

    r_mat = (p_mat - BASE_P5[None, None, :]) / BASE_P5[None, None, :]
    s3_paid = np.where(r_mat <= 0.0, 1.00,
              np.where(r_mat <= 0.10, 0.90,
              np.where(r_mat <= 0.20, 0.75, 0.60)))
    s3_all = np.concatenate([s3_paid, np.ones((P, 3, 1))], axis=2)

    st_loads = np.zeros((P, 3), dtype=float)
    d_actual = d_budget.copy()
    for _step in range(6):
        st_U = st_loads / ST_CAPS[None, :]
        st_S2 = np.where(st_U <= 0.60, 1.00,
                np.where(st_U <= 0.75, 0.93,
                np.where(st_U <= 0.85, 0.85,
                np.where(st_U <= 0.95, 0.72, 0.60))))
        st_svc_w = np.einsum('sc,pcj->psj', ST_COMM_MAT, d_budget if _step == 0 else d_actual)
        st_s3 = np.sum(st_svc_w * s3_all, axis=2) / np.maximum(np.sum(st_svc_w, axis=2), 1e-12)
        comm_S = np.clip(0.2 * COMM_S1[None, :] + 0.3 * st_S2[:, COMM_ST_IDX] + 0.5 * st_s3[:, COMM_ST_IDX], 0.6, 1.0)
        d_actual = d_budget * comm_S[:, :, None]
        new_loads = np.einsum('sc,pc->ps', ST_COMM_MAT, comm_budget_tot * comm_S) * LOAD_FACTOR
        if _step > 0 and np.all(np.abs(new_loads - st_loads) <= 1e-9 * np.maximum(1.0, new_loads)):
            st_loads = new_loads
            break
        st_loads = new_loads

    st_U = st_loads / ST_CAPS[None, :]
    st_S2 = np.where(st_U <= 0.60, 1.00,
            np.where(st_U <= 0.75, 0.93,
            np.where(st_U <= 0.85, 0.85,
            np.where(st_U <= 0.95, 0.72, 0.60))))
    st_svc_actual = np.einsum('sc,pcj->psj', ST_COMM_MAT, d_actual)
    st_s3 = np.sum(st_svc_actual * s3_all, axis=2) / np.maximum(np.sum(st_svc_actual, axis=2), 1e-12)
    comm_S = np.clip(0.2 * COMM_S1[None, :] + 0.3 * st_S2[:, COMM_ST_IDX] + 0.5 * st_s3[:, COMM_ST_IDX], 0.6, 1.0)
    d_actual = d_budget * comm_S[:, :, None]
    st_svc_actual = np.einsum('sc,pcj->psj', ST_COMM_MAT, d_actual)

    obj_vals = -np.sum(comm_S * COMM_POP[None, :], axis=1) / TOTAL_POP

    m_rev = np.sum(st_svc_actual[:, :, :5] * p_mat, axis=2)
    m_cost = np.sum(st_svc_actual * DIR_COST6[None, None, :], axis=2)
    profit = (m_rev - m_cost) * 12.0
    sub_raw = np.sum(st_svc_actual[:, :, :5], axis=2) * CFG_BASE.SUBSIDY_PER_TRIP * 12.0
    sub = np.minimum(sub_raw, ST_SUB_CAPS[None, :])
    pr = (profit + sub - ST_OP_COSTS[None, :]) / ST_OP_COSTS[None, :]

    raw_cvs = np.sum(
        np.maximum(0.0, pr - CFG_BASE.PROFIT_RATE_LIMIT) + np.maximum(0.0, CFG_BASE.PROFIT_RATE_MIN - pr),
        axis=1
    )
    cv_vals = raw_cvs / 3.0
    feas = cv_vals < 1e-6
    return obj_vals, cv_vals, feas, pr


def sbx_and_poly_mutation(parents_genes: np.ndarray, pc: float = 0.90, eta_c: float = 20.0,
                          pm: float = 0.30, eta_m: float = 20.0) -> np.ndarray:
    N = parents_genes.shape[0]
    half = N // 2
    p1 = parents_genes[:half]
    p2 = parents_genes[half:2 * half]
    c1, c2 = p1.copy(), p2.copy()

    do_cx = (np.random.rand(half, N_GENES) < pc) & (np.abs(p1 - p2) > 1e-14)
    y1 = np.minimum(p1, p2)
    y2 = np.maximum(p1, p2)
    diff = np.maximum(y2 - y1, 1e-14)
    u = np.random.rand(half, N_GENES)

    beta1 = 1.0 + 2.0 * (y1 - XL[None, :]) / diff
    alpha1 = 2.0 - np.power(beta1, -(eta_c + 1.0))
    bq1 = np.where(
        u <= 1.0 / alpha1,
        np.power(u * alpha1, 1.0 / (eta_c + 1.0)),
        np.power(1.0 / np.maximum(2.0 - u * alpha1, 1e-14), 1.0 / (eta_c + 1.0))
    )
    new_c1 = np.clip(0.5 * ((y1 + y2) - bq1 * diff), XL[None, :], XU[None, :])

    beta2 = 1.0 + 2.0 * (XU[None, :] - y2) / diff
    alpha2 = 2.0 - np.power(beta2, -(eta_c + 1.0))
    bq2 = np.where(
        u <= 1.0 / alpha2,
        np.power(u * alpha2, 1.0 / (eta_c + 1.0)),
        np.power(1.0 / np.maximum(2.0 - u * alpha2, 1e-14), 1.0 / (eta_c + 1.0))
    )
    new_c2 = np.clip(0.5 * ((y1 + y2) + bq2 * diff), XL[None, :], XU[None, :])

    c1 = np.where(do_cx, new_c1, c1)
    c2 = np.where(do_cx, new_c2, c2)
    off = np.vstack([c1, c2])
    if N % 2 == 1:
        off = np.vstack([off, parents_genes[-1:]])

    do_mut = np.random.rand(N, N_GENES) < pm
    span = XU[None, :] - XL[None, :]
    d1 = (off - XL[None, :]) / span
    d2 = (XU[None, :] - off) / span
    um = np.random.rand(N, N_GENES)
    mpow = 1.0 / (eta_m + 1.0)
    val1 = 2.0 * um + (1.0 - 2.0 * um) * np.power(np.maximum(1.0 - d1, 0.0), eta_m + 1.0)
    dq1 = np.power(np.maximum(val1, 0.0), mpow) - 1.0
    val2 = 2.0 * (1.0 - um) + 2.0 * (um - 0.5) * np.power(np.maximum(1.0 - d2, 0.0), eta_m + 1.0)
    dq2 = 1.0 - np.power(np.maximum(val2, 0.0), mpow)
    dq = np.where(um <= 0.5, dq1, dq2)
    off = np.where(do_mut, np.clip(off + dq * span, XL[None, :], XU[None, :]), off)
    return off


def run_pricing_ga_experiment(K: int, N: int, max_iter: int, do_migration: bool,
                              penalty_mode: str, lam_init: float, seed: int,
                              protect_elite: bool = True, reeval_migrant_penalty: bool = True,
                              trace: dict = None, record_curve: bool = True,
                              record_final_pop: bool = False) -> dict:


    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)

    total_pop = K * N
    init_all = np.random.uniform(XL[None, :], XU[None, :], size=(total_pop, N_GENES))
    o_all, c_all, f_all, pr_all = eval_batch_unified(init_all)
    fe_count = total_pop

    islands = []
    for k in range(K):
        s, e = k * N, (k + 1) * N
        g = init_all[s:e].copy()
        o = o_all[s:e].copy()
        c = c_all[s:e].copy()
        f = f_all[s:e].copy()
        p = pr_all[s:e].copy()
        fit = np.where(f, o, o + lam_init * c)
        islands.append({"g": g, "o": o, "c": c, "f": f, "p": p, "fit": fit, "lam": lam_init})

    def select_top_n(co, cc, cf, cfit, n_keep):
        order = np.argsort(cfit)
        if protect_elite:
            feas_idx = np.flatnonzero(cf)
            if feas_idx.size > 0:
                best_f = feas_idx[np.argmin(co[feas_idx])]
                kept = [best_f]
                for idx in order:
                    if idx != best_f:
                        kept.append(idx)
                        if len(kept) == n_keep:
                            break
                return np.array(kept, dtype=int)
        return order[:n_keep]

    best_feas_hist = []
    first_feas_gen = None
    for isl in islands:
        if np.any(isl["f"]):
            first_feas_gen = 0

    cv_pop_curve = [float(np.mean(c_all))] if record_curve else None
    feas_pop_curve = [float(np.mean(f_all)) * 100.0] if record_curve else None

    for gen in range(1, max_iter + 1):
        off_mats = []
        for k in range(K):
            isl = islands[k]
            cand = np.random.randint(0, N, size=(N, CFG_BASE.TOURNAMENT_SIZE))
            score = isl["fit"][cand]
            win_col = np.argmin(score, axis=1)
            winners = cand[np.arange(N), win_col]
            parents_g = isl["g"][winners]
            off_g = sbx_and_poly_mutation(
                parents_g, pc=CFG_BASE.PC, eta_c=CFG_BASE.SBX_ETA, pm=CFG_BASE.Pm, eta_m=CFG_BASE.POLY_ETA
            )
            off_mats.append(off_g)

        all_off_g = np.vstack(off_mats)
        all_off_o, all_off_c, all_off_f, all_off_p = eval_batch_unified(all_off_g)
        fe_count += all_off_g.shape[0]

        for k in range(K):
            isl = islands[k]
            s, e = k * N, (k + 1) * N
            og, oo, oc, of, op = all_off_g[s:e], all_off_o[s:e], all_off_c[s:e], all_off_f[s:e], all_off_p[s:e]
            ofit = np.where(of, oo, oo + isl["lam"] * oc)

            cg = np.vstack([isl["g"], og])
            co = np.concatenate([isl["o"], oo])
            cc = np.concatenate([isl["c"], oc])
            cf = np.concatenate([isl["f"], of])
            cp = np.vstack([isl["p"], op])
            cfit = np.concatenate([isl["fit"], ofit])

            keep = select_top_n(co, cc, cf, cfit, N)
            isl["g"], isl["o"], isl["c"], isl["f"], isl["p"], isl["fit"] = (
                cg[keep], co[keep], cc[keep], cf[keep], cp[keep], cfit[keep]
            )

            if penalty_mode == "adaptive" and (gen - 1) % CFG_BASE.LAMBDA_ADJUST_PERIOD == 0:
                rho_k = float(np.mean(isl["f"]))
                prog = 1.0 + CFG_BASE.GAMMA * ((gen - 1) / float(max_iter))
                new_lam = isl["lam"] * prog * math.exp(CFG_BASE.BETA * (CFG_BASE.RHO_STAR - rho_k))
                isl["lam"] = float(np.clip(new_lam, CFG_BASE.LAMBDA_MIN, CFG_BASE.LAMBDA_MAX))
                isl["fit"] = np.where(isl["f"], isl["o"], isl["o"] + isl["lam"] * isl["c"])

        if do_migration and K > 1 and gen % CFG_BASE.Gm == 0:
            n_mig = max(1, int(round(N * CFG_BASE.mr)))
            migrants = []
            for k in range(K):
                isl = islands[k]
                top_idx = select_top_n(isl["o"], isl["c"], isl["f"], isl["fit"], n_mig)
                migrants.append((
                    isl["g"][top_idx].copy(),
                    isl["o"][top_idx].copy(),
                    isl["c"][top_idx].copy(),
                    isl["f"][top_idx].copy(),
                    isl["p"][top_idx].copy(),
                    isl["fit"][top_idx].copy(),
                ))
            if trace is not None and "mig_snap" not in trace:
                trace["mig_snap"] = {"gen": gen, "before": [
                    {"p": isl["p"].copy(), "o": isl["o"].copy(), "c": isl["c"].copy()} for isl in islands]}
            for k in range(K):
                isl = islands[k]
                mg, mo, mc, mf, mp, mfit_src = migrants[(k - 1) % K]
                if reeval_migrant_penalty:
                    mfit = np.where(mf, mo, mo + isl["lam"] * mc)
                else:
                    mfit = mfit_src
                cg = np.vstack([isl["g"], mg])
                co = np.concatenate([isl["o"], mo])
                cc = np.concatenate([isl["c"], mc])
                cf = np.concatenate([isl["f"], mf])
                cp = np.vstack([isl["p"], mp])
                cfit = np.concatenate([isl["fit"], mfit])
                keep = select_top_n(co, cc, cf, cfit, N)
                isl["g"], isl["o"], isl["c"], isl["f"], isl["p"], isl["fit"] = (
                    cg[keep], co[keep], cc[keep], cf[keep], cp[keep], cfit[keep]
                )

        if trace is not None and "mig_snap" in trace and "after" not in trace["mig_snap"]:
            trace["mig_snap"]["after"] = [
                {"p": isl["p"].copy(), "o": isl["o"].copy(), "c": isl["c"].copy()} for isl in islands]

        all_o = np.concatenate([isl["o"] for isl in islands])
        all_c = np.concatenate([isl["c"] for isl in islands])
        all_f = np.concatenate([isl["f"] for isl in islands])

        if record_curve:
            cv_pop_curve.append(float(np.mean(all_c)))
            feas_pop_curve.append(float(np.mean(all_f)) * 100.0)

        if trace is not None:
            trace.setdefault("gen", []).append(gen)
            trace.setdefault("feas_island", []).append([float(np.mean(isl["f"])) for isl in islands])
            trace.setdefault("lam_island", []).append([float(isl["lam"]) for isl in islands])
            trace.setdefault("cv_pop", []).append(float(np.mean(all_c)))
            trace.setdefault("best_o", []).append(float(-np.min(all_o)))
            trace.setdefault("best_feas_o", []).append(
                float(-np.min(all_o[all_f])) if np.any(all_f) else 0.0)
        if np.any(all_f):
            if first_feas_gen is None:
                first_feas_gen = gen
            best_feas_hist.append(float(-np.min(all_o[all_f])))
        else:
            best_feas_hist.append(0.0)

    runtime = time.perf_counter() - t0
    all_g = np.vstack([isl["g"] for isl in islands])
    all_o = np.concatenate([isl["o"] for isl in islands])
    all_c = np.concatenate([isl["c"] for isl in islands])
    all_f = np.concatenate([isl["f"] for isl in islands])
    all_p = np.vstack([isl["p"] for isl in islands])

    pop_feas_ratio = float(np.mean(all_f)) * 100.0
    cv_pop = float(np.mean(all_c))

    span = XU - XL
    norm_g = (all_g - XL[None, :]) / span[None, :]
    pop_diversity = float(np.mean(np.std(norm_g, axis=0)))

    if np.any(all_f):
        f_idx = np.flatnonzero(all_f)
        best_i = f_idx[np.argmin(all_o[f_idx])]
        final_sat = float(-all_o[best_i])
        cv_best = float(all_c[best_i])
        is_feas = True
        conv_gen = max_iter
        for g_idx, val in enumerate(best_feas_hist):
            if val >= final_sat - 1e-5:
                conv_gen = g_idx + 1
                break
    else:
        best_i = int(np.argmin(all_c))
        final_sat = float(-all_o[best_i])
        cv_best = float(all_c[best_i])
        is_feas = False
        conv_gen = max_iter

    pr_best = all_p[best_i] * 100.0
    best_compliant = bool(
        np.all((all_p[best_i] >= CFG_BASE.PROFIT_RATE_MIN - 1e-6) & (all_p[best_i] <= CFG_BASE.PROFIT_RATE_LIMIT + 1e-6))
    )

    res = {
        "seed": seed,
        "sat": final_sat,
        "cv_best": cv_best,
        "cv_pop": cv_pop,
        "is_feas": is_feas,
        "best_compliant": best_compliant,
        "pop_feas_ratio": pop_feas_ratio,
        "pop_diversity": pop_diversity,
        "first_feas_gen": first_feas_gen if first_feas_gen is not None else max_iter,
        "conv_gen": conv_gen,
        "conv_fe": (conv_gen + 1) * total_pop,
        "fe_count": fe_count,
        "runtime": runtime,
        "pr_best": pr_best,
        "genes": all_g[best_i],
    }
    if record_curve:
        res["cv_pop_curve"] = np.array(cv_pop_curve, dtype=float)
        res["feas_pop_curve"] = np.array(feas_pop_curve, dtype=float)
    if record_final_pop:
        res["final_pop_sat"] = -all_o.copy()
        res["final_pop_cv"] = all_c.copy()
        res["final_pop_feas"] = all_f.copy()
        res["final_pop_pr"] = all_p.copy() * 100.0
    return res


def setup_sci_style():


    plt.rcParams.update({
        "font.family": "sans-serif",


        "font.sans-serif": [
            "Arial", "Helvetica", "DejaVu Sans", "Microsoft YaHei", "SimHei"
        ],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": False,
        "svg.fonttype": "path",
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "savefig.format": "svg",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#C4CCD2",
        "axes.labelcolor": "#3D4A54",
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.titlecolor": "#4A565E",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.color": "#9AA6AE",
        "ytick.color": "#9AA6AE",
        "xtick.labelcolor": "#5A6672",
        "ytick.labelcolor": "#5A6672",
        "legend.fontsize": 8.2,
        "legend.frameon": False,
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "grid.alpha": 1.0,
        "text.color": "#3D4A54",
    })


def _grid_y(ax, which: str = "major"):

    kw = dict(axis="y", color=SCI_GRID, linewidth=0.7, linestyle="-", alpha=1.0)
    if which != "major":
        kw.update(which=which, linewidth=0.5)
    ax.grid(True, **kw)
    ax.set_axisbelow(True)


_ACTIVE = dict(
        palette=dict(single_ga="#A8C0C3", no_mig="#6B9A9E", ring_fixed="#35737A",
                     ring_elite="#123F45", im_apga="#D9483B", feas_zone="#9DB8A4"),
        ink="#20302F", grid="#EEF1F1", ref="#4A5758", mute="#93A3A3", tie="#C6D2D2",
        band_soft="#EDF4F0", band_neutral="#F3F6F6", band_faint="#F7FAF8", band_accent="#F8E3DF",
        cmap=["#FAFCFC", "#D2E3E3", "#8CB9BB", "#3D7A80", "#123F45"])

SCI_PALETTE = dict(_ACTIVE["palette"])
SCI_INK = _ACTIVE["ink"]
SCI_GRID = _ACTIVE["grid"]
SCI_REF = _ACTIVE["ref"]
SCI_MUTE = _ACTIVE["mute"]
SCI_TIE = _ACTIVE["tie"]
SCI_BAND_SOFT = _ACTIVE["band_soft"]
SCI_BAND_FAINT = _ACTIVE["band_faint"]
SCI_BAND_ACCENT = _ACTIVE["band_accent"]
SCI_BAND_NEUTRAL = _ACTIVE["band_neutral"]
SCI_SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_C", _ACTIVE["cmap"])


_SVG_STYLE_RE = re.compile(r'style="([^"]*)"')
_SVG_FILL_OP = re.compile(r'fill-opacity:\s*([0-9.]+)')
_SVG_STROKE_OP = re.compile(r'stroke-opacity:\s*([0-9.]+)')
_SVG_OP = re.compile(r'(?<!-)\bopacity:\s*([0-9.]+)')
_SVG_FILL = re.compile(r'fill:\s*(#[0-9a-fA-F]{6})')
_SVG_STROKE = re.compile(r'stroke:\s*(#[0-9a-fA-F]{6})')
_SVG_ATTR_FILL = re.compile(r'\bfill="(#[0-9a-fA-F]{6})"')
_SVG_ATTR_STROKE = re.compile(r'\bstroke="(#[0-9a-fA-F]{6})"')
_SVG_ATTR_FILL_OP = re.compile(r'\bfill-opacity="([0-9.]+)"')
_SVG_ATTR_STROKE_OP = re.compile(r'\bstroke-opacity="([0-9.]+)"')


def _blend_on_white(hex_color: str, alpha: float) -> str:

    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    return '#{:02x}{:02x}{:02x}'.format(
        round(255 - a * (255 - r)), round(255 - a * (255 - g)), round(255 - a * (255 - b)))


def flatten_svg_alpha_inplace(svg_path: str) -> None:


    with open(svg_path, 'r', encoding='utf-8') as f:
        txt = f.read()

    def _fix_style(m: re.Match) -> str:
        body = m.group(1)
        if 'opacity' not in body:
            return m.group(0)
        gop = _SVG_OP.search(body)
        fop = _SVG_FILL_OP.search(body)
        sop = _SVG_STROKE_OP.search(body)
        a_gen = float(gop.group(1)) if gop else None
        a_fill = float(fop.group(1)) if fop else a_gen
        a_stroke = float(sop.group(1)) if sop else a_gen

        fm = _SVG_FILL.search(body)
        if fm and a_fill is not None:
            body = _SVG_FILL.sub(f'fill: {_blend_on_white(fm.group(1), a_fill)}', body, count=1)
            body = _SVG_FILL_OP.sub('', body)
        sm = _SVG_STROKE.search(body)
        if sm and a_stroke is not None:
            body = _SVG_STROKE.sub(f'stroke: {_blend_on_white(sm.group(1), a_stroke)}', body, count=1)
            body = _SVG_STROKE_OP.sub('', body)
        body = _SVG_OP.sub('', body)
        body = re.sub(r';\s*;+', ';', body)
        body = re.sub(r'^\s*;\s*|\s*;\s*$', '', body)
        body = re.sub(r'\s{2,}', ' ', body).strip()
        return f'style="{body}"'

    txt = _SVG_STYLE_RE.sub(_fix_style, txt)

    def _pair(t, color_re, op_re):
        edits = []
        for m in re.finditer(r'<[^>]+>', t):
            tag = m.group(0)
            cm, om = color_re.search(tag), op_re.search(tag)
            if cm and om:
                new_tag = color_re.sub(_blend_on_white(cm.group(1), float(om.group(1))), tag, count=1)
                new_tag = re.sub(r'\s{2,}', ' ', op_re.sub('', new_tag))
                edits.append((m.start(), m.end(), new_tag))
        for s, e, nt in reversed(edits):
            t = t[:s] + nt + t[e:]
        return t

    txt = _pair(txt, _SVG_ATTR_FILL, _SVG_ATTR_FILL_OP)
    txt = _pair(txt, _SVG_ATTR_STROKE, _SVG_ATTR_STROKE_OP)

    with open(svg_path, 'w', encoding='utf-8') as f:
        f.write(txt)


def save_and_prepare_svg(fig, out_dir: str, filename: str) -> str:

    os.makedirs(out_dir, exist_ok=True)
    if not filename.lower().endswith(".svg"):
        filename = filename + ".svg"
    svg_path = os.path.join(out_dir, filename)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    flatten_svg_alpha_inplace(svg_path)
    return svg_path


def _short(name: str) -> str:

    if "IM-APGA" in name:
        return "IM-APGA"
    if "elite" in name:
        return "Ring mig. + elite"
    if "Ring mig" in name:
        return "Ring mig. + fixed pen."
    if "no mig" in name:
        return "Multi-island, no mig."
    if "Single-pop" in name:
        return "Single-pop. GA"
    return name


def plot_fig3_cv_convergence(runs_exp3: dict, max_iter: int, out_dir: str) -> str:


    fig, ax = plt.subplots(figsize=(6.4, 3.60))
    fig.canvas.manager.set_window_title("Fig 3: CV_pop convergence (SVG)")

    gens = np.arange(0, max_iter + 1)
    style_map = [
        ("1. Single-pop GA (V=1, W=350, fixed lambda=0.05)", SCI_PALETTE["single_ga"], "--", "o"),
        ("2. Multi-island, no mig. (V=7, W=50, fixed lambda=0.05)", SCI_PALETTE["no_mig"], "-.", "^"),
        ("3. Ring mig. + fixed pen. (lambda=0.05)", SCI_PALETTE["ring_fixed"], ":", "s"),
        ("4. Ring mig. + elite (lambda=0.05)", SCI_PALETTE["ring_elite"], "-", "D"),
        ("5. Full IM-APGA (lambda0=0.05, ring mig. + adaptive pen.)", SCI_PALETTE["im_apga"], "-", "*"),
    ]
    FLOOR = 3e-4

    for name, color, ls, mk in style_map:
        mat = np.vstack([r["cv_pop_curve"] for r in runs_exp3[name]])
        mean_c = np.mean(mat, axis=0)
        std_c = np.std(mat, axis=0)
        is_im = "Full IM-APGA" in name


        if is_im:
            lw, ms, zo = 2.4, 5.0, 5
        else:
            lw, ms, zo = 1.05, 3.6, 3
        ax.plot(gens, np.maximum(mean_c, FLOOR), linestyle=ls, color=color, linewidth=lw,
                marker=mk, markevery=max(1, max_iter // 8), markersize=ms,
                label=_short(name), zorder=zo)
        if is_im:


            pass

    im_runs = runs_exp3["5. Full IM-APGA (lambda0=0.05, ring mig. + adaptive pen.)"]
    im_mean = np.mean(np.vstack([r["cv_pop_curve"] for r in im_runs]), axis=0)
    _ = im_mean

    ax.set_yscale("log")
    ax.set_ylim(FLOOR, 14.0)
    ax.set_xlim(0, max_iter)
    ax.set_xlabel("Generation $t$", fontsize=9.8)
    ax.set_ylabel("Population mean $CV_{\\mathrm{pop}}(t)$  (log scale)", fontsize=9.8, labelpad=6)
    ax.legend(loc="upper right", fontsize=8.4, ncol=1, framealpha=0.92, handlelength=2.0,
              borderpad=0.5, labelspacing=0.35)

    _grid_y(ax)
    fig.subplots_adjust(left=0.140, right=0.975, top=0.955, bottom=0.145)
    return save_and_prepare_svg(fig, out_dir, "Fig7_CV_Convergence_Lambda005.svg")


def plot_fig4_feasibility_curve_and_heatmap(runs_exp3: dict, heatmap_mat: np.ndarray,
                                            lam_list: list, method_labels: list,
                                            max_iter: int, out_dir: str) -> str:


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.15), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.canvas.manager.set_window_title("Fig 4: Feasibility evolution and heatmap (SVG)")

    gens = np.arange(0, max_iter + 1)
    style_map = [
        ("1. Single-pop GA (V=1, W=350, fixed lambda=0.05)", SCI_PALETTE["single_ga"], "--", "o"),
        ("2. Multi-island, no mig. (V=7, W=50, fixed lambda=0.05)", SCI_PALETTE["no_mig"], "-.", "^"),
        ("3. Ring mig. + fixed pen. (lambda=0.05)", SCI_PALETTE["ring_fixed"], ":", "s"),
        ("4. Ring mig. + elite (lambda=0.05)", SCI_PALETTE["ring_elite"], "-", "D"),
        ("5. Full IM-APGA (lambda0=0.05, ring mig. + adaptive pen.)", SCI_PALETTE["im_apga"], "-", "*"),
    ]

    for name, color, ls, mk in style_map:
        mat = np.vstack([r["feas_pop_curve"] for r in runs_exp3[name]])
        mean_f = np.mean(mat, axis=0)
        std_f = np.std(mat, axis=0)
        is_im = "Full IM-APGA" in name


        if is_im:
            lw, ms, zo = 2.4, 5.0, 5
        else:
            lw, ms, zo = 1.05, 3.0, 3
        ax1.plot(gens, mean_f, linestyle=ls, color=color, linewidth=lw,
                 marker=mk, markevery=max(1, max_iter // 8), markersize=ms,
                 label=f"{_short(name)} ({mean_f[-1]:.0f}%)",
                 zorder=zo)
        if is_im:
            ax1.fill_between(gens, np.clip(mean_f - std_f, 0, 100), np.clip(mean_f + std_f, 0, 100),
                             color=SCI_BAND_ACCENT, alpha=1.0, linewidth=0, zorder=1)

    rho_star_pct = CFG_BASE.RHO_STAR * 100.0
    ax1.axhline(rho_star_pct, color=SCI_REF, linestyle="--", linewidth=1.3,
                label=f"Regulatory target $\\rho^*$ = {rho_star_pct:.0f}%", zorder=2)

    ax1.set_xlim(0, max_iter)
    ax1.set_ylim(-3, 103)
    ax1.set_xlabel("Generation $t$", fontsize=9.8)
    ax1.set_ylabel("Population feasibility $\\rho_{\\mathrm{pop}}(t)$ (%)", fontsize=9.8)
    ax1.text(0.5, -0.22, r"(a) Feasibility trajectories ($\lambda_0 = 0.05$)",
             transform=ax1.transAxes, ha="center", va="top",
             fontsize=10.2, fontweight="bold", color=SCI_INK)
    _h, _l = ax1.get_legend_handles_labels()
    fig.legend(_h, _l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), frameon=False,
               fontsize=8.4, handlelength=2.0, columnspacing=2.0)
    _grid_y(ax1)

    im = ax2.imshow(heatmap_mat, cmap=SCI_SEQ_CMAP, aspect="auto", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Final-generation feasibility (%)", fontsize=9.5)
    cbar.outline.set_edgecolor(SCI_GRID)
    cbar.ax.tick_params(length=2.5, width=0.7)

    ax2.set_xticks(np.arange(len(lam_list)))
    ax2.set_xticklabels([f"$\\lambda_0$={v:g}" for v in lam_list], fontsize=9.2)
    ax2.set_yticks(np.arange(len(method_labels)))
    _label_map = {
        "Single-pop GA (fixed)": "Single-pop. GA",
        "Multi-island, no mig. (fixed)": "No migration",
        "Ring mig. (fixed)": "Ring mig.\n(fixed pen.)",
        "Ring mig. (+ elite)": "Ring mig.\n(+ elite)",
        "Full IM-APGA (adaptive)": "IM-APGA",
    }
    ax2.set_yticklabels([_label_map.get(m, m) for m in method_labels], fontsize=9.0)
    ax2.set_xlabel("Initial penalty $\\lambda_0$", fontsize=9.8)
    ax2.text(0.5, -0.22, "(b) Terminal feasibility sensitivity heatmap",
             transform=ax2.transAxes, ha="center", va="top",
             fontsize=10.2, fontweight="bold", color=SCI_INK)
    ax2.tick_params(top=False, right=False, length=0)

    for i in range(heatmap_mat.shape[0]):
        for j in range(heatmap_mat.shape[1]):
            val = heatmap_mat[i, j]

            ax2.text(j, i, f"{val:.0f}", ha="center", va="center",
                     color="white" if val > 58 else SCI_INK,
                     fontsize=9.0, fontweight="bold")


    ax2.set_xticks(np.arange(-0.5, len(lam_list), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(method_labels), 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.0, linestyle="-")
    ax2.tick_params(which="minor", length=0)

    fig.subplots_adjust(left=0.082, right=0.975, top=0.835, bottom=0.220, wspace=0.34)
    return save_and_prepare_svg(fig, out_dir, "Fig8_Feasibility_Sensitivity_Heatmap.svg")


def main():
    setup_sci_style()

    N_RUNS = 25
    K_ISLANDS = 7
    N_PER_ISLAND = 50
    TOTAL_POP = K_ISLANDS * N_PER_ISLAND
    MAX_ITER = 120
    seeds = [42 + i * 7 for i in range(N_RUNS)]

    print("=" * 120)
    print(f"[Stage 2 Fig 7 & Fig 8 Config] Total pop = {TOTAL_POP} (1x{TOTAL_POP} vs {K_ISLANDS}x{N_PER_ISLAND}) | "
          f"Generations = {MAX_ITER} | Runs = {N_RUNS}")
    print("=" * 120)


    exp3_configs = [
        ("1. Single-pop GA (V=1, W=350, fixed lambda=0.05)",
         lambda s: run_pricing_ga_experiment(1, TOTAL_POP, MAX_ITER, False, "fixed", 0.05, s, protect_elite=False)),
        ("2. Multi-island, no mig. (V=7, W=50, fixed lambda=0.05)",
         lambda s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, False, "fixed", 0.05, s, protect_elite=False)),
        ("3. Ring mig. + fixed pen. (lambda=0.05)",
         lambda s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, True, "fixed", 0.05, s, protect_elite=False)),
        ("4. Ring mig. + elite (lambda=0.05)",
         lambda s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, True, "fixed", 0.05, s, protect_elite=True)),
        ("5. Full IM-APGA (lambda0=0.05, ring mig. + adaptive pen.)",
         lambda s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, True, "adaptive", 0.05, s, protect_elite=True)),
    ]
    runs_exp3 = {name: [fn(s) for s in seeds] for name, fn in exp3_configs}


    lam_grid = [0.05, 0.2, 1.0, 10.0, 500.0]
    heatmap_methods = [
        ("Single-pop GA (fixed)",
         lambda l0, s: run_pricing_ga_experiment(1, TOTAL_POP, MAX_ITER, False, "fixed", l0, s, protect_elite=False, record_curve=False)),
        ("Multi-island, no mig. (fixed)",
         lambda l0, s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, False, "fixed", l0, s, protect_elite=False, record_curve=False)),
        ("Ring mig. (fixed)",
         lambda l0, s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, True, "fixed", l0, s, protect_elite=False, record_curve=False)),
        ("Ring mig. (+ elite)",
         lambda l0, s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, True, "fixed", l0, s, protect_elite=True, record_curve=False)),
        ("Full IM-APGA (adaptive)",
         lambda l0, s: run_pricing_ga_experiment(K_ISLANDS, N_PER_ISLAND, MAX_ITER, True, "adaptive", l0, s, protect_elite=True, record_curve=False)),
    ]
    exp3_keys = [name for name, _ in exp3_configs]
    heatmap_mat = np.zeros((len(heatmap_methods), len(lam_grid)), dtype=float)

    for m_i, (_, m_fn) in enumerate(heatmap_methods):
        for l_j, l0 in enumerate(lam_grid):
            if l0 == 0.05:
                heatmap_mat[m_i, l_j] = float(np.mean([r["pop_feas_ratio"] for r in runs_exp3[exp3_keys[m_i]]]))
            else:
                runs_tmp = [m_fn(l0, s) for s in seeds]
                heatmap_mat[m_i, l_j] = float(np.mean([r["pop_feas_ratio"] for r in runs_tmp]))


    df_hm = pd.DataFrame(
        np.round(heatmap_mat, 1),
        index=[m[0] for m in heatmap_methods],
        columns=[f"λ0={v:g}" for v in lam_grid]
    )
    print("\n[Fig 8(b) Terminal Population Feasibility Rate (%) Matrix]")
    print(df_hm.to_string())


    svg_out_dir = CUR_DIR
    svg_paths = [
        plot_fig3_cv_convergence(runs_exp3, MAX_ITER, svg_out_dir),
        plot_fig4_feasibility_curve_and_heatmap(
            runs_exp3, heatmap_mat, lam_grid, [m[0] for m in heatmap_methods], MAX_ITER, svg_out_dir
        ),
    ]
    for idx, p in enumerate(svg_paths, 1):
        print(f"  [SVG {idx}/2] Generated: {p}")


if __name__ == "__main__":
    main()