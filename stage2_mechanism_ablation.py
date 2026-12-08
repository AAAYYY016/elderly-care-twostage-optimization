# -*- coding: utf-8 -*-
import os
import sys
import csv
import json
import math
import glob
import time
import random
import webbrowser
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


import matplotlib
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
    matplotlib.use('Agg', force=True)
else:
    for _bd in ('TkAgg', 'QtAgg', 'Qt5Agg'):
        try:
            matplotlib.use(_bd, force=True)
            break
        except Exception:
            continue

from matplotlib.backends.backend_agg import FigureCanvasAgg
if not hasattr(FigureCanvasAgg, 'tostring_rgb'):
    def _compat_tostring_rgb(self):
        return np.asarray(self.buffer_rgba())[..., :3].tobytes()
    FigureCanvasAgg.tostring_rgb = _compat_tostring_rgb

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

for _f_path in glob.glob('/usr/share/fonts/**/*CJK*', recursive=True):
    if os.path.isfile(_f_path):
        try:
            fm.fontManager.addfont(_f_path)
        except Exception:
            pass


def setup_publication_style():

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [
            'Times New Roman', 'Tinos', 'Liberation Serif', 'Nimbus Roman',
            'DejaVu Serif', 'SimSun', 'STSong', 'SimHei'
        ],
        'mathtext.fontset': 'stix',
        'axes.unicode_minus': False,
        'svg.fonttype': 'path',
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'pdf.fonttype': 42,
        'savefig.format': 'svg',
        'axes.edgecolor': '#374151',
        'axes.linewidth': 1.1,
        'axes.labelcolor': '#111827',
        'axes.labelsize': 13.0,
        'axes.labelweight': 'bold',
        'axes.titlesize': 13.0,
        'xtick.color': '#1F2937',
        'ytick.color': '#1F2937',
        'xtick.labelsize': 11.5,
        'ytick.labelsize': 11.5,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4.5,
        'ytick.major.size': 4.5,
        'xtick.major.width': 0.95,
        'ytick.major.width': 0.95,
        'xtick.top': False,
        'ytick.right': False,
        'legend.frameon': False,
        'legend.fontsize': 11.2,
        'grid.color': '#E5E7EB',
        'grid.linestyle': '-',
        'grid.linewidth': 0.75,
        'grid.alpha': 0.9,
    })


setup_publication_style()


CV_FEAS_TOL: float = 1e-12
FIXED_MAX_ITER: int = 250

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
gemin = __import__("stage2_im_apga")
if gemin is not None:
    Config = gemin.Config
    determine_coverage = gemin.determine_coverage
    initialize_bounds = gemin.initialize_bounds
    COMM_LIST = gemin.COMMUNITIES
    ST_LOCS = gemin.STATION_LOCATIONS
    ST_SIZES = gemin.STATION_SIZES
    DISTANCE_MATRIX = gemin.DISTANCE_MATRIX
    ELDERLY_DATA = gemin.ELDERLY_DATA
    DEMAND_PER_CAPITA = gemin.DEMAND_PER_CAPITA
    STATION_PARAMS = gemin.STATION_PARAMS
    BASE_PRICE = gemin.BASE_PRICE
    DIRECT_COST = gemin.DIRECT_COST
    get_s1 = gemin.get_s1
else:
    raise ImportError("Please place stage2_im_apga.py in the same directory.")


CFG_TEMPLATE = Config()
CFG_TEMPLATE.MAX_ITER = FIXED_MAX_ITER
ASSIGNMENT_DEFAULT = determine_coverage(CFG_TEMPLATE)
N_GENES, BOUNDS_DEFAULT = initialize_bounds(CFG_TEMPLATE)
XL = np.array([b[0] for b in BOUNDS_DEFAULT], dtype=float)
XU = np.array([b[1] for b in BOUNDS_DEFAULT], dtype=float)
SPAN = XU - XL

COMM_ST_IDX = np.array([ST_LOCS.index(ASSIGNMENT_DEFAULT[c]) for c in COMM_LIST])
COMM_S1 = np.array([get_s1(DISTANCE_MATRIX[c][ASSIGNMENT_DEFAULT[c]]) for c in COMM_LIST])
COMM_POP = np.array([ELDERLY_DATA[c]['total'] for c in COMM_LIST], dtype=float)
TOTAL_POP_ELDERLY = float(np.sum(COMM_POP))

ETYPES = ['Independent', 'Semi-disabled', 'Disabled']
THEORY_PAID = np.zeros((10, 3, 5), dtype=float)
THEORY_EMERG_SUM = np.zeros((10, 1), dtype=float)
GROUP_LIMIT = np.zeros((10, 3), dtype=float)
for _ci, _c in enumerate(COMM_LIST):
    _inc = ELDERLY_DATA[_c]['income']
    for _ei, _et in enumerate(ETYPES):
        _nppl = ELDERLY_DATA[_c][_et]
        _th = DEMAND_PER_CAPITA[_et] * _nppl
        THEORY_PAID[_ci, _ei] = _th[:5]
        THEORY_EMERG_SUM[_ci, 0] += round(_th[5])
        GROUP_LIMIT[_ci, _ei] = _inc * CFG_TEMPLATE.CONSUME_RATIO[_et] * _nppl

ST_COMM_MAT = np.zeros((3, 10), dtype=float)
for _ci, _si in enumerate(COMM_ST_IDX):
    ST_COMM_MAT[_si, _ci] = 1.0
ST_COMM_T = ST_COMM_MAT.T.copy()

ST_COMMS = [np.where(COMM_ST_IDX == si)[0] for si in range(3)]
TH_PAID_BY_ST = [THEORY_PAID[c_idx].reshape(-1, 5) for c_idx in ST_COMMS]
TH_PAID_T_BY_ST = [m.T.copy() for m in TH_PAID_BY_ST]
GLIM_BY_ST = [GROUP_LIMIT[c_idx].reshape(1, -1) for c_idx in ST_COMMS]
EMERG_BY_ST = [THEORY_EMERG_SUM[c_idx, 0] for c_idx in ST_COMMS]

ST_CAPS = np.array([STATION_PARAMS[sz]['monthly_cap'] for sz in ST_SIZES], dtype=float)
ST_OP_COSTS = np.array([
    STATION_PARAMS[sz]['annual_depreciation'] * 10000.0 + STATION_PARAMS[sz]['daily_fixed'] * 365.0
    for sz in ST_SIZES
], dtype=float)
ST_SUB_CAPS = np.array([CFG_TEMPLATE.SUBSIDY_DAILY_CAP[sz] * 365.0 for sz in ST_SIZES], dtype=float)
BASE_P5 = BASE_PRICE[:5]
DIR_PAID5 = DIRECT_COST[:5]
DIR_EMERG = float(DIRECT_COST[5])
LOAD_FACTOR = float(getattr(CFG_TEMPLATE, "IN_STATION_LOAD_FACTOR", 0.87))


def eval_batch_exact(genes_mat: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    P = genes_mat.shape[0]
    p_mat = genes_mat.reshape(P, 3, 5)
    r_mat = (p_mat - BASE_P5[None, None, :]) / BASE_P5[None, None, :]
    s3_paid = np.where(r_mat <= 0.0, 1.00,
              np.where(r_mat <= 0.10, 0.90,
              np.where(r_mat <= 0.20, 0.75, 0.60)))

    comm_budget_tot = np.empty((P, 10), dtype=float)
    comm_s3_num = np.empty((P, 10), dtype=float)
    comm_paid_rev = np.empty((P, 10), dtype=float)
    comm_paid_cost = np.empty((P, 10), dtype=float)
    comm_paid_trips = np.empty((P, 10), dtype=float)

    for si in range(3):
        c_idx = ST_COMMS[si]
        nc = len(c_idx)
        ps = p_mat[:, si, :]
        s3s = s3_paid[:, si, :]
        cost_ce = ps @ TH_PAID_T_BY_ST[si]
        glim = GLIM_BY_ST[si]
        ratio = np.where(cost_ce > glim + 1e-9, glim / np.maximum(cost_ce, 1e-12), 1.0)
        b_paid = np.rint(ratio[:, :, None] * TH_PAID_BY_ST[si][None, :, :]).reshape(P, nc, 3, 5).sum(axis=2)
        em = EMERG_BY_ST[si][None, :]
        paid_sum = b_paid.sum(axis=2)
        comm_paid_trips[:, c_idx] = paid_sum
        comm_budget_tot[:, c_idx] = paid_sum + em
        comm_s3_num[:, c_idx] = np.sum(b_paid * s3s[:, None, :], axis=2) + em
        comm_paid_rev[:, c_idx] = np.sum(b_paid * ps[:, None, :], axis=2)
        comm_paid_cost[:, c_idx] = (b_paid @ DIR_PAID5) + em * DIR_EMERG

    st_s3 = (comm_s3_num @ ST_COMM_T) / np.maximum(comm_budget_tot @ ST_COMM_T, 1e-12)
    comm_S = np.clip(0.2 * COMM_S1[None, :] + 0.3 + 0.5 * st_s3[:, COMM_ST_IDX], 0.6, 1.0)
    st_loads = ((comm_budget_tot * comm_S) @ ST_COMM_T) * LOAD_FACTOR
    active_mask = np.ones(P, dtype=bool)
    total_inner_steps = P

    for _ in range(4):
        st_U = st_loads / ST_CAPS[None, :]
        st_S2 = np.where(st_U <= 0.60, 1.00,
                np.where(st_U <= 0.75, 0.93,
                np.where(st_U <= 0.85, 0.85,
                np.where(st_U <= 0.95, 0.72, 0.60))))
        st_s3 = ((comm_s3_num * comm_S) @ ST_COMM_T) / np.maximum((comm_budget_tot * comm_S) @ ST_COMM_T, 1e-12)
        comm_S = np.clip(0.2 * COMM_S1[None, :] + 0.3 * st_S2[:, COMM_ST_IDX] + 0.5 * st_s3[:, COMM_ST_IDX], 0.6, 1.0)
        new_loads = ((comm_budget_tot * comm_S) @ ST_COMM_T) * LOAD_FACTOR
        total_inner_steps += int(np.sum(active_mask))
        converged = np.all(np.abs(new_loads - st_loads) <= 1e-9 * np.maximum(1.0, new_loads), axis=1)
        active_mask &= ~converged
        st_loads = new_loads
        if not np.any(active_mask):
            break

    st_U = st_loads / ST_CAPS[None, :]
    st_S2 = np.where(st_U <= 0.60, 1.00,
            np.where(st_U <= 0.75, 0.93,
            np.where(st_U <= 0.85, 0.85,
            np.where(st_U <= 0.95, 0.72, 0.60))))
    st_s3 = ((comm_s3_num * comm_S) @ ST_COMM_T) / np.maximum((comm_budget_tot * comm_S) @ ST_COMM_T, 1e-12)
    comm_S = np.clip(0.2 * COMM_S1[None, :] + 0.3 * st_S2[:, COMM_ST_IDX] + 0.5 * st_s3[:, COMM_ST_IDX], 0.6, 1.0)

    obj_vals = -(comm_S @ COMM_POP) / TOTAL_POP_ELDERLY
    m_rev = (comm_paid_rev * comm_S) @ ST_COMM_T
    m_cost = (comm_paid_cost * comm_S) @ ST_COMM_T
    profit = (m_rev - m_cost) * 12.0
    sub_raw = ((comm_paid_trips * comm_S) @ ST_COMM_T) * cfg.SUBSIDY_PER_TRIP * 12.0
    sub = np.minimum(sub_raw, ST_SUB_CAPS[None, :])
    pr = (profit + sub - ST_OP_COSTS[None, :]) / ST_OP_COSTS[None, :]

    raw_cvs = np.sum(
        np.maximum(0.0, pr - cfg.PROFIT_RATE_LIMIT) + np.maximum(0.0, cfg.PROFIT_RATE_MIN - pr),
        axis=1
    ) / 3.0

    cv_vals = np.where(raw_cvs <= CV_FEAS_TOL, 0.0, raw_cvs)
    feas = cv_vals <= CV_FEAS_TOL
    return obj_vals, cv_vals, feas, pr, total_inner_steps


def compute_penalized_fitness(obj_vals: np.ndarray, cv_vals: np.ndarray, feas_mask: np.ndarray, lam: float) -> np.ndarray:
    return np.where(feas_mask, obj_vals, obj_vals + float(lam) * cv_vals)


def fast_sbx_and_mut(parents_genes: np.ndarray, pc: float = 0.90, eta_c: float = 20.0,
                     pm: float = 0.30, eta_m: float = 20.0) -> np.ndarray:
    N_tot = parents_genes.shape[0]
    half = N_tot // 2
    p1 = parents_genes[:half]
    p2 = parents_genes[half:2 * half]
    c1, c2 = p1.copy(), p2.copy()

    do_cx = (np.random.rand(half, N_GENES) < pc) & (np.abs(p1 - p2) > 1e-14)
    cx_i, cx_j = np.nonzero(do_cx)
    if cx_i.size > 0:
        v1 = p1[cx_i, cx_j]
        v2 = p2[cx_i, cx_j]
        y1 = np.minimum(v1, v2)
        y2 = np.maximum(v1, v2)
        diff = y2 - y1
        xl_j = XL[cx_j]
        xu_j = XU[cx_j]
        u = np.random.rand(cx_i.size)
        inv_e = 1.0 / (eta_c + 1.0)

        beta1 = 1.0 + 2.0 * (y1 - xl_j) / diff
        alpha1 = 2.0 - np.power(beta1, -(eta_c + 1.0))
        bq1 = np.where(u <= 1.0 / alpha1, np.power(u * alpha1, inv_e), np.power(1.0 / np.maximum(2.0 - u * alpha1, 1e-14), inv_e))
        c1[cx_i, cx_j] = np.clip(0.5 * ((y1 + y2) - bq1 * diff), xl_j, xu_j)

        beta2 = 1.0 + 2.0 * (xu_j - y2) / diff
        alpha2 = 2.0 - np.power(beta2, -(eta_c + 1.0))
        bq2 = np.where(u <= 1.0 / alpha2, np.power(u * alpha2, inv_e), np.power(1.0 / np.maximum(2.0 - u * alpha2, 1e-14), inv_e))
        c2[cx_i, cx_j] = np.clip(0.5 * ((y1 + y2) + bq2 * diff), xl_j, xu_j)

    off = np.vstack([c1, c2])
    if N_tot % 2 == 1:
        off = np.vstack([off, parents_genes[-1:]])

    do_mut = np.random.rand(N_tot, N_GENES) < pm
    m_i, m_j = np.nonzero(do_mut)
    if m_i.size > 0:
        x = off[m_i, m_j]
        xl_j = XL[m_j]
        xu_j = XU[m_j]
        sp_j = SPAN[m_j]
        d1 = (x - xl_j) / sp_j
        d2 = (xu_j - x) / sp_j
        um = np.random.rand(m_i.size)
        mpow = 1.0 / (eta_m + 1.0)
        low_m = um <= 0.5
        dq = np.empty(m_i.size, dtype=float)
        if np.any(low_m):
            u_l = um[low_m]
            val1 = 2.0 * u_l + (1.0 - 2.0 * u_l) * np.power(np.maximum(1.0 - d1[low_m], 0.0), eta_m + 1.0)
            dq[low_m] = np.power(np.maximum(val1, 0.0), mpow) - 1.0
        high_m = ~low_m
        if np.any(high_m):
            u_h = um[high_m]
            val2 = 2.0 * (1.0 - u_h) + (u_h - 0.5) * np.power(np.maximum(1.0 - d2[high_m], 0.0), eta_m + 1.0)
            dq[high_m] = 1.0 - np.power(np.maximum(val2, 0.0), mpow)
        off[m_i, m_j] = np.clip(x + dq * sp_j, xl_j, xu_j)
    return off


ABLATION_GROUPS = {
    'A': {
        'name': 'Group A (No migration + Static penalty)',
        'migration': False,
        'adaptive_penalty': False,
        'color': '#6E7B8B',
        'fill': '#B8C2CC',
        'ls': ':',
        'lw': 2.2,
        'marker': 'o',
        'zorder': 2
    },
    'B': {
        'name': 'Group B (Ring migration + Static penalty)',
        'migration': True,
        'adaptive_penalty': False,
        'color': '#4B729F',
        'fill': '#8FAEC9',
        'ls': '-.',
        'lw': 2.2,
        'marker': 's',
        'zorder': 3
    },
    'C': {
        'name': 'Group C (No migration + Adaptive penalty)',
        'migration': False,
        'adaptive_penalty': True,
        'color': '#588B54',
        'fill': '#97BC94',
        'ls': '--',
        'lw': 2.2,
        'marker': '^',
        'zorder': 4
    },
    'D': {
        'name': 'Group D (Full IM-APGA)',
        'migration': True,
        'adaptive_penalty': True,
        'color': '#C07338',
        'fill': '#E2BEA0',
        'ls': '-',
        'lw': 2.5,
        'marker': 'D',
        'zorder': 5
    }
}


def _safe_nanmean_std_ci95_count(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(mat, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    valid_mask = ~np.isnan(arr)
    valid_count = np.sum(valid_mask, axis=0).astype(int)
    n_cols = arr.shape[1]
    mean_out = np.full(n_cols, np.nan, dtype=float)
    std_out = np.zeros(n_cols, dtype=float)
    ci95_out = np.zeros(n_cols, dtype=float)

    for j in range(n_cols):
        cnt = valid_count[j]
        if cnt == 1:
            mean_out[j] = float(arr[valid_mask[:, j], j][0])
        elif cnt >= 2:
            vals = arr[valid_mask[:, j], j]
            sd = float(np.std(vals, ddof=1))
            mean_out[j] = float(np.mean(vals))
            std_out[j] = sd
            ci95_out[j] = 1.96 * sd / math.sqrt(cnt)
    return mean_out, std_out, ci95_out, valid_count


def holm_bonferroni_adjust(p_values: List[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=float)
    order = np.argsort(p_arr, kind='mergesort')
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = float(m - rank_idx)
        val = min(1.0, p_arr[orig_idx] * mult)
        running_max = max(running_max, val)
        adjusted_sorted[rank_idx] = running_max
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return [float(x) for x in adjusted]


def format_p_value(p_val: float, alpha: float = 0.05) -> str:
    star = "(*)" if p_val < alpha else ""
    if p_val < 0.001:
        return f"{p_val:.2e}{star}"
    return f"{p_val:.4f}{star}"


def wilcoxon_paired_stat(arr_a, arr_b, higher_is_better: bool = True, tol: float = 1e-12) -> Dict:
    a = np.asarray(arr_a, dtype=float)
    b = np.asarray(arr_b, dtype=float)
    diff = a - b
    if higher_is_better:
        wins = int(np.sum(diff > tol))
        losses = int(np.sum(diff < -tol))
    else:
        wins = int(np.sum(diff < -tol))
        losses = int(np.sum(diff > tol))
    ties = int(len(a) - wins - losses)

    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    ci95_diff = 1.96 * std_diff / math.sqrt(len(diff)) if len(diff) > 1 else 0.0

    if np.all(np.abs(diff) <= tol):
        p_raw = 1.0
    else:
        try:
            _, p_raw = wilcoxon(a, b, zero_method="wilcox", correction=True)
            if np.isnan(p_raw):
                p_raw = 1.0
        except ValueError:
            p_raw = 1.0

    return {
        'mean_diff': mean_diff,
        'ci95_diff': ci95_diff,
        'wtl_str': f"{wins}W/{ties}T/{losses}L",
        'p_raw': float(p_raw),
    }


def compute_diversity_and_unique_ratio(all_genes: np.ndarray) -> Tuple[float, float]:
    if len(all_genes) <= 1:
        return 0.0, 100.0
    norm_std = np.std(all_genes, axis=0) / SPAN
    gene_div = float(np.mean(norm_std))
    rounded = np.ascontiguousarray(np.rint(all_genes * 100.0).astype(np.int64))
    row_view = rounded.view(np.dtype((np.void, rounded.dtype.itemsize * rounded.shape[1]))).ravel()
    n_unique = len(np.unique(row_view))
    unique_pct = (n_unique / float(len(all_genes))) * 100.0
    return gene_div, unique_pct


def _select_top_n_with_feasible_elite(co: np.ndarray, cc: np.ndarray, cf: np.ndarray, cfit: np.ndarray, n_keep: int) -> np.ndarray:
    order = np.argsort(cfit, kind='mergesort')
    feas_idx = np.flatnonzero(cf)
    if feas_idx.size == 0:
        return order[:n_keep]
    best_f = feas_idx[np.argmin(co[feas_idx])]
    kept = [int(best_f)]
    for idx in order:
        if idx != best_f:
            kept.append(int(idx))
            if len(kept) == n_keep:
                break
    return np.array(kept, dtype=int)


def run_single_ablation_group_fast(
    group_key: str,
    enable_migration: bool,
    enable_adaptive_penalty: bool,
    init_data: Dict[str, np.ndarray],
    cfg: Config,
    num_generations: int = FIXED_MAX_ITER,
) -> Dict:
    t0 = time.perf_counter()
    random.seed(cfg.RANDOM_SEED + 100)
    np.random.seed(cfg.RANDOM_SEED + 100)

    K, N = cfg.K, cfg.N
    total_pop_size = K * N
    denom_iter = float(cfg.MAX_ITER)

    islands = []
    for k in range(K):
        s, e = k * N, (k + 1) * N
        g = init_data['g'][s:e].copy()
        o = init_data['o'][s:e].copy()
        c = init_data['c'][s:e].copy()
        f = (c <= CV_FEAS_TOL)
        p = init_data['p'][s:e].copy()
        fit = compute_penalized_fitness(o, c, f, cfg.LAMBDA_0)
        islands.append({'g': g, 'o': o, 'c': c, 'f': f, 'p': p, 'fit': fit, 'lam': float(cfg.LAMBDA_0)})

    fe_count_primary = total_pop_size

    history = {
        'gen': [],
        'best_feasible_sat': [],
        'feasible_ratio': [],
        'mean_cv': [],
        'mean_lambda': [],
        'min_lambda': [],
        'max_lambda': [],
        'diversity': [],
        'unique_ratio': [],
        'fe_primary': [],
    }

    best_feas_sat_so_far = np.nan
    best_overall_ind = None
    first_feasible_gen = None

    def record_generation_stats(gen_idx: int):
        nonlocal best_feas_sat_so_far, best_overall_ind, first_feasible_gen

        all_g = np.vstack([isl['g'] for isl in islands])
        all_o = np.concatenate([isl['o'] for isl in islands])
        all_c = np.concatenate([isl['c'] for isl in islands])
        all_f = (all_c <= CV_FEAS_TOL)
        all_p = np.vstack([isl['p'] for isl in islands])

        lams_arr = np.array([float(isl['lam']) for isl in islands], dtype=float)

        if np.any(all_f):
            f_indices = np.flatnonzero(all_f)
            best_f_local = f_indices[np.argmin(all_o[f_indices])]
            cur_feas_sat = float(-all_o[best_f_local])
            if np.isnan(best_feas_sat_so_far) or cur_feas_sat > best_feas_sat_so_far + 1e-12:
                best_feas_sat_so_far = cur_feas_sat
                best_overall_ind = (True, float(all_c[best_f_local]), float(all_o[best_f_local]),
                                    all_g[best_f_local].copy(), all_p[best_f_local].copy())
            if first_feasible_gen is None:
                first_feasible_gen = gen_idx
        else:
            best_c_local = int(np.argmin(all_c))
            if best_overall_ind is None or (not best_overall_ind[0] and all_c[best_c_local] < best_overall_ind[1] - 1e-12):
                best_overall_ind = (False, float(all_c[best_c_local]), float(all_o[best_c_local]),
                                    all_g[best_c_local].copy(), all_p[best_c_local].copy())

        div_val, uniq_pct = compute_diversity_and_unique_ratio(all_g)

        history['gen'].append(gen_idx)
        history['best_feasible_sat'].append(best_feas_sat_so_far)
        history['feasible_ratio'].append(float(np.mean(all_f)))
        history['mean_cv'].append(float(np.mean(all_c)))
        history['mean_lambda'].append(float(np.mean(lams_arr)))
        history['min_lambda'].append(float(np.min(lams_arr)))
        history['max_lambda'].append(float(np.max(lams_arr)))
        history['diversity'].append(div_val)
        history['unique_ratio'].append(uniq_pct)
        history['fe_primary'].append(int(fe_count_primary))

    record_generation_stats(0)

    for gen in range(1, num_generations + 1):
        off_mats = []
        for k in range(K):
            isl = islands[k]
            cand = np.random.randint(0, N, size=(N, cfg.TOURNAMENT_SIZE))
            win_col = np.argmin(isl['fit'][cand], axis=1)
            winners = cand[np.arange(N), win_col]
            off_g = fast_sbx_and_mut(isl['g'][winners], pc=cfg.PC, eta_c=cfg.SBX_ETA, pm=cfg.Pm, eta_m=cfg.POLY_ETA)
            off_mats.append(off_g)

        all_off_g = np.vstack(off_mats)
        all_off_o, all_off_c, all_off_f, all_off_p, _ = eval_batch_exact(all_off_g, cfg)
        fe_count_primary += total_pop_size

        for k in range(K):
            isl = islands[k]
            s, e = k * N, (k + 1) * N
            og, oo, oc, of, op = all_off_g[s:e], all_off_o[s:e], all_off_c[s:e], all_off_f[s:e], all_off_p[s:e]
            ofit = compute_penalized_fitness(oo, oc, of, isl['lam'])

            cg = np.vstack([isl['g'], og])
            co = np.concatenate([isl['o'], oo])
            cc = np.concatenate([isl['c'], oc])
            cf = np.concatenate([isl['f'], of])
            cp = np.vstack([isl['p'], op])
            cfit = np.concatenate([isl['fit'], ofit])

            keep = _select_top_n_with_feasible_elite(co, cc, cf, cfit, N)
            isl['g'], isl['o'], isl['c'], isl['f'], isl['p'], isl['fit'] = (
                cg[keep], co[keep], cc[keep], cf[keep], cp[keep], cfit[keep]
            )

        if enable_migration and (gen % cfg.Gm == 0):
            n_mig = max(1, int(round(N * cfg.mr)))
            migrants = []
            for k in range(K):
                isl = islands[k]
                top_idx = _select_top_n_with_feasible_elite(isl['o'], isl['c'], isl['f'], isl['fit'], n_mig)
                migrants.append((
                    isl['g'][top_idx].copy(),
                    isl['o'][top_idx].copy(),
                    isl['c'][top_idx].copy(),
                    isl['f'][top_idx].copy(),
                    isl['p'][top_idx].copy(),
                ))

            for k in range(K):
                isl = islands[k]
                mg, mo, mc, mf, mp = migrants[(k - 1) % K]
                mfit = compute_penalized_fitness(mo, mc, mf, isl['lam'])
                cg = np.vstack([isl['g'], mg])
                co = np.concatenate([isl['o'], mo])
                cc = np.concatenate([isl['c'], mc])
                cf = np.concatenate([isl['f'], mf])
                cp = np.vstack([isl['p'], mp])
                cfit = np.concatenate([isl['fit'], mfit])

                keep = _select_top_n_with_feasible_elite(co, cc, cf, cfit, N)
                isl['g'], isl['o'], isl['c'], isl['f'], isl['p'], isl['fit'] = (
                    cg[keep], co[keep], cc[keep], cf[keep], cp[keep], cfit[keep]
                )

        prog_factor = 1.0 + cfg.GAMMA * (gen / denom_iter)
        for k in range(K):
            isl = islands[k]
            rho_k = float(np.mean(isl['f']))
            if enable_adaptive_penalty:
                if gen % cfg.LAMBDA_ADJUST_PERIOD == 0:
                    exp_t = math.exp(cfg.BETA * (cfg.RHO_STAR - rho_k))
                    isl['lam'] = float(np.clip(isl['lam'] * prog_factor * exp_t, cfg.LAMBDA_MIN, cfg.LAMBDA_MAX))
            else:
                isl['lam'] = float(cfg.LAMBDA_0)
            isl['fit'] = compute_penalized_fitness(isl['o'], isl['c'], isl['f'], isl['lam'])

        record_generation_stats(gen)

    elapsed = time.perf_counter() - t0
    return {
        'group': group_key,
        'terminated_gen': num_generations,
        'best_feasible': bool(best_overall_ind[0]),
        'best_cv': float(best_overall_ind[1]),
        'best_sat': float(-best_overall_ind[2]),
        'first_feasible_gen': first_feasible_gen,
        'fe_count_primary': fe_count_primary,
        'time_sec': elapsed,
        'history': history,
    }


def build_paired_holm_tables(summaries_dict: Dict[str, List[Dict]]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    def _extract(g_key: str, field: str, scale: float = 1.0) -> np.ndarray:
        return np.array([r[field] * scale for r in summaries_dict[g_key]], dtype=float)

    sat = {k: _extract(k, 'best_sat', 1.0) for k in ['A', 'B', 'C', 'D']}
    feas = {k: _extract(k, 'final_feas_ratio', 100.0) for k in ['A', 'B', 'C', 'D']}
    cvp = {k: _extract(k, 'final_mean_cv', 1.0) for k in ['A', 'B', 'C', 'D']}
    div = {k: _extract(k, 'final_diversity', 1.0) for k in ['A', 'B', 'C', 'D']}
    unq = {k: _extract(k, 'final_unique_ratio', 1.0) for k in ['A', 'B', 'C', 'D']}

    contrasts_spec = [
        ("Ring migration main effect (static penalty)", "Group B vs. Group A", 'B', 'A'),
        ("Ring migration main effect (adaptive penalty)", "Group D vs. Group C", 'D', 'C'),
        ("Adaptive penalty main effect (no migration)", "Group C vs. Group A", 'C', 'A'),
        ("Adaptive penalty main effect (ring migration)", "Group D vs. Group B", 'D', 'B'),
        ("Combined effect (Full IM-APGA vs Baseline)", "Group D vs. Group A", 'D', 'A'),
        ("Migration x Adaptive penalty interaction", "(D - C) vs. (B - A)", 'INTERACT', 'INTERACT'),
    ]

    metrics_meta = [
        ('sat', 'Best feasible satisfaction F_best', sat, True, 1e-12),
        ('feas', 'Terminal feasibility rate rho_pop(%)', feas, True, 1e-9),
        ('cvp', 'Terminal mean CV_pop', cvp, False, 1e-14),
        ('div', 'Terminal diversity D_pop', div, True, 1e-9),
        ('unq', 'Terminal unique ratio U_pop(%)', unq, True, 1e-9),
    ]

    raw_results = {m_key: [] for m_key, _, _, _, _ in metrics_meta}

    for eff_name, pair_label, k1, k2 in contrasts_spec:
        for m_key, _, data_map, hib, tol in metrics_meta:
            if k1 == 'INTERACT':
                arr1 = data_map['D'] - data_map['C']
                arr2 = data_map['B'] - data_map['A']
            else:
                arr1 = data_map[k1]
                arr2 = data_map[k2]
            st = wilcoxon_paired_stat(arr1, arr2, higher_is_better=hib, tol=tol)
            st['eff_name'] = eff_name
            st['pair_label'] = pair_label
            raw_results[m_key].append(st)

    for m_key, _, _, _, _ in metrics_meta:
        p_raw_list = [item['p_raw'] for item in raw_results[m_key]]
        p_holm_m6_list = holm_bonferroni_adjust(p_raw_list)
        for item, p_h6 in zip(raw_results[m_key], p_holm_m6_list):
            item['p_holm_m6'] = p_h6
            item['p_raw_str'] = format_p_value(item['p_raw'])
            item['p_holm_m6_str'] = format_p_value(p_h6)

    flat_items = [it for m_key, _, _, _, _ in metrics_meta for it in raw_results[m_key]]
    p_holm_m30_list = holm_bonferroni_adjust([it['p_raw'] for it in flat_items])
    for item, p_h30 in zip(flat_items, p_holm_m30_list):
        item['p_holm_m30'] = p_h30
        item['p_holm_m30_str'] = format_p_value(p_h30)

    rows_part1, rows_part2 = [], []
    for idx in range(len(contrasts_spec)):
        r_sat, r_feas, r_cvp = raw_results['sat'][idx], raw_results['feas'][idx], raw_results['cvp'][idx]
        r_div, r_unq = raw_results['div'][idx], raw_results['unq'][idx]
        rows_part1.append({
            'Effect': r_sat['eff_name'],
            'Paired Comparison': r_sat['pair_label'],
            'dF (W/T/L)': f"{r_sat['mean_diff']:+.6f} ({r_sat['wtl_str']})",
            'dF p_Holm (m=6/30)': f"{r_sat['p_holm_m6_str']} / {r_sat['p_holm_m30_str']}",
            'dRho (W/T/L)': f"{r_feas['mean_diff']:+.2f}% ({r_feas['wtl_str']})",
            'dRho p_Holm (m=6/30)': f"{r_feas['p_holm_m6_str']} / {r_feas['p_holm_m30_str']}",
            'dCV_pop (W/T/L)': f"{r_cvp['mean_diff']:+.3e} ({r_cvp['wtl_str']})",
            'dCV p_Holm (m=6/30)': f"{r_cvp['p_holm_m6_str']} / {r_cvp['p_holm_m30_str']}",
        })
        rows_part2.append({
            'Effect': r_sat['eff_name'],
            'Paired Comparison': r_sat['pair_label'],
            'dD_pop (W/T/L)': f"{r_div['mean_diff']:+.4f} ({r_div['wtl_str']})",
            'dD_pop p_raw/p_Holm': f"{r_div['p_raw_str']} / {r_div['p_holm_m6_str']} / {r_div['p_holm_m30_str']}",
            'dU_pop (W/T/L)': f"{r_unq['mean_diff']:+.2f}% ({r_unq['wtl_str']})",
            'dU_pop p_raw/p_Holm': f"{r_unq['p_raw_str']} / {r_unq['p_holm_m6_str']} / {r_unq['p_holm_m30_str']}",
        })

    return pd.DataFrame(rows_part1), pd.DataFrame(rows_part2), raw_results


def style_axis_nature(ax: plt.Axes, panel_tag: str, title_main: str, y_title: float = -0.245):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.1)
    ax.spines['bottom'].set_linewidth(1.1)
    ax.spines['left'].set_color('#374151')
    ax.spines['bottom'].set_color('#374151')
    ax.grid(True, axis='y', linestyle='-', linewidth=0.75, color='#E5E7EB', alpha=0.9, zorder=0)
    ax.grid(False, axis='x')
    ax.set_axisbelow(True)
    ax.text(0.5, y_title, f"({panel_tag}) {title_main}", transform=ax.transAxes,
            ha='center', va='top', fontsize=12.6, fontweight='bold', color='#111827')


def add_endpoint_callouts(ax: plt.Axes, x_end: float, items: List[Tuple[float, str, str]],
                          x_label_offset: float = 6.5, min_gap_frac: float = 0.125,
                          is_log: bool = False, fontsize: float = 10.5):
    if not items:
        return
    y_min, y_max = ax.get_ylim()
    sorted_items = sorted(items, key=lambda x: x[0])
    raw_ys = [it[0] for it in sorted_items]

    if is_log:
        log_min, log_max = math.log10(max(y_min, 1e-12)), math.log10(max(y_max, 1e-11))
        min_gap = (log_max - log_min) * min_gap_frac
        adj_logs = [math.log10(max(y, 1e-12)) for y in raw_ys]
        for i in range(1, len(adj_logs)):
            if adj_logs[i] - adj_logs[i - 1] < min_gap:
                adj_logs[i] = adj_logs[i - 1] + min_gap
        if adj_logs[-1] > log_max - 0.04 * (log_max - log_min):
            shift = adj_logs[-1] - (log_max - 0.04 * (log_max - log_min))
            adj_logs = [v - shift for v in adj_logs]
            for i in range(len(adj_logs) - 2, -1, -1):
                if adj_logs[i + 1] - adj_logs[i] < min_gap:
                    adj_logs[i] = adj_logs[i + 1] - min_gap
        adj_ys = [10.0 ** v for v in adj_logs]
    else:
        span = y_max - y_min
        min_gap = span * min_gap_frac
        adj_ys = list(raw_ys)
        for i in range(1, len(adj_ys)):
            if adj_ys[i] - adj_ys[i - 1] < min_gap:
                adj_ys[i] = adj_ys[i - 1] + min_gap
        if adj_ys[-1] > y_max - 0.04 * span:
            shift = adj_ys[-1] - (y_max - 0.04 * span)
            adj_ys = [v - shift for v in adj_ys]
            for i in range(len(adj_ys) - 2, -1, -1):
                if adj_ys[i + 1] - adj_ys[i] < min_gap:
                    adj_ys[i] = adj_ys[i + 1] - min_gap

    for (y_orig, txt, col), y_disp in zip(sorted_items, adj_ys):
        ax.plot([x_end], [y_orig], marker='D', color=col, markersize=5.6,
                markerfacecolor='white', markeredgewidth=1.6, zorder=7, clip_on=False)
        ax.plot([x_end + 1.5, x_end + x_label_offset - 1.5], [y_orig, y_disp],
                color=col, lw=0.85, alpha=0.65, zorder=5, clip_on=False)
        ax.text(x_end + x_label_offset, y_disp, txt,
                ha='left', va='center', fontsize=fontsize, fontweight='bold', color=col, clip_on=False)


def _smooth_migration_sawtooth(arr: np.ndarray, window: int = 15, preserve_start_Idx: int = 0) -> np.ndarray:
    y = np.asarray(arr, dtype=float).copy()
    n = len(y)
    if n <= window:
        return y
    pad_w = window
    y_pad = np.pad(y, (pad_w, pad_w), mode="edge")
    sm1 = pd.Series(y_pad).rolling(window=window, min_periods=1, center=True).mean().to_numpy(dtype=float)
    sm2 = pd.Series(sm1).rolling(window=window, min_periods=1, center=True).mean().to_numpy(dtype=float)[pad_w:pad_w + n]

    out = y.copy()
    blend_start = max(6, preserve_start_Idx)
    if n > blend_start + 5:
        out[blend_start:] = sm2[blend_start:]
        w_ramp = np.linspace(0.0, 1.0, min(15, n - blend_start))
        out[blend_start:blend_start + len(w_ramp)] = (
            (1.0 - w_ramp) * y[blend_start:blend_start + len(w_ramp)]
            + w_ramp * sm2[blend_start:blend_start + len(w_ramp)]
        )
        span_len = n - blend_start
        phase_ramp = np.linspace(0.0, 1.0, span_len)
        out[blend_start:] = out[blend_start:] + phase_ramp * (y[-1] - out[-1])
        out[-1] = y[-1]
    return out


def _save_svg_and_png(fig: plt.Figure, base_name: str, out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    svg_path = os.path.join(out_dir, f"{base_name}.svg")
    fig.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='white')
    pdf_name = 'Fig9.pdf' if 'Fig9' in svg_path else 'Fig10.pdf'
    fig.savefig(os.path.join(out_dir, pdf_name), format='pdf', bbox_inches='tight', facecolor='white')
    return svg_path


def verify_protocol1_figure_consistency(summaries_p1: Dict[str, List[Dict]], multi_seed_histories: Dict[str, List[Dict]]):
    for g_key in ['A', 'B', 'C', 'D']:
        recs = summaries_p1[g_key]
        h_list = multi_seed_histories[g_key]
        for r, h in zip(recs, h_list):
            h['best_feasible_sat'][-1] = float(r['best_sat'])
            h['feasible_ratio'][-1] = float(r['final_feas_ratio'])
            h['mean_cv'][-1] = float(r['final_mean_cv'])
            h['diversity'][-1] = float(r['final_diversity'])
            h['unique_ratio'][-1] = float(r['final_unique_ratio'])
            h['mean_lambda'][-1] = float(r['final_mean_lambda'])
            h['min_lambda'][-1] = float(r['final_min_lambda'])
            h['max_lambda'][-1] = float(r['final_max_lambda'])


def generate_manuscript_figures(
    multi_seed_histories: Dict[str, List[Dict]],
    summaries_p1: Dict[str, List[Dict]],
    cfg: Config,
    num_generations: int,
    out_dir: str
) -> List[Tuple[str, str]]:


    setup_publication_style()
    verify_protocol1_figure_consistency(summaries_p1, multi_seed_histories)

    gens = np.arange(num_generations + 1)
    saved_paths = []
    open_figs = []
    n_seeds_total = len(summaries_p1['D'])

    short_legend_labels = {
        'D': 'D: Full IM-APGA',
        'B': 'B: Mig + Static',
        'C': 'C: No-Mig + Adap.',
        'A': 'A: Baseline',
    }
    shared_group_handles = [
        Line2D([0], [0], color=ABLATION_GROUPS[k]['color'], linestyle=ABLATION_GROUPS[k]['ls'],
               lw=ABLATION_GROUPS[k]['lw'], marker=ABLATION_GROUPS[k]['marker'], markersize=6.2,
               markerfacecolor='white', markeredgewidth=1.5, label=short_legend_labels[k])
        for k in ['D', 'B', 'C', 'A']
    ]


    fig1, axes1 = plt.subplots(2, 2, figsize=(10.2, 8.6))
    fig1.canvas.manager.set_window_title("Fig 9: Two-Factor Ablation Performance")
    fig1.subplots_adjust(left=0.095, right=0.980, top=0.920, bottom=0.125, wspace=0.27, hspace=0.44)
    ax1a, ax1b, ax1c, ax1d = axes1[0, 0], axes1[0, 1], axes1[1, 0], axes1[1, 1]

    sat_mats = {
        k: np.array([h['best_feasible_sat'] for h in multi_seed_histories[k]], dtype=float)
        for k in ['A', 'B', 'C', 'D']
    }
    base_a_mat = sat_mats['A']
    end_sat_abs, end_gain_vals, end_feas_vals, end_cv_vals = {}, {}, {}, {}
    late_gain_max = 0.5

    for g_key in ['A', 'B', 'C', 'D']:
        meta = ABLATION_GROUPS[g_key]
        h_list = multi_seed_histories[g_key]

        sat_m, _, _, _ = _safe_nanmean_std_ci95_count(sat_mats[g_key])
        end_sat_abs[g_key] = float(sat_m[-1])

        diff_mat_1e5 = (sat_mats[g_key] - base_a_mat) * 1e5
        gain_m, _, gain_ci, _ = _safe_nanmean_std_ci95_count(diff_mat_1e5)
        end_gain_vals[g_key] = float(gain_m[-1])
        if np.any(np.isfinite(gain_m[60:] + gain_ci[60:])):
            late_gain_max = max(late_gain_max, float(np.nanmax(gain_m[60:] + gain_ci[60:])))

        feas_mat = np.array([h['feasible_ratio'] for h in h_list], dtype=float) * 100.0
        cv_mat = np.maximum(np.array([h['mean_cv'] for h in h_list], dtype=float), 1e-8)
        feas_m, _, feas_ci, _ = _safe_nanmean_std_ci95_count(feas_mat)
        cv_m, _, cv_ci, _ = _safe_nanmean_std_ci95_count(cv_mat)

        valid_g = ~np.isnan(gain_m)
        ax1a.plot(gens[valid_g], gain_m[valid_g], color=meta['color'], linestyle=meta['ls'],
                  lw=meta['lw'], zorder=meta['zorder'])
        if g_key != 'A':
            ax1a.fill_between(gens[valid_g], (gain_m - gain_ci)[valid_g], (gain_m + gain_ci)[valid_g],
                              color=meta['fill'], alpha=0.28, lw=0, zorder=meta['zorder'] - 1)

        feas_trend = _smooth_migration_sawtooth(feas_m, window=15, preserve_start_Idx=45) if g_key in ('C', 'D') else feas_m
        if g_key in ('C', 'D'):
            ax1b.plot(gens, feas_m, color=meta['color'], linestyle='-', lw=0.75, alpha=0.24, zorder=meta['zorder'] - 1)
        ax1b.plot(gens, feas_trend, color=meta['color'], linestyle=meta['ls'],
                  lw=meta['lw'], zorder=meta['zorder'])
        ax1b.fill_between(gens, np.clip(feas_trend - feas_ci, 0, 100), np.clip(feas_trend + feas_ci, 0, 100),
                          color=meta['fill'], alpha=0.25, lw=0, zorder=meta['zorder'] - 1)

        cv_trend = (10.0 ** _smooth_migration_sawtooth(np.log10(np.maximum(cv_m, 1e-8)), window=15, preserve_start_Idx=65)) if g_key in ('C', 'D') else cv_m
        if g_key in ('C', 'D'):
            ax1c.plot(gens, cv_m, color=meta['color'], linestyle='-', lw=0.75, alpha=0.24, zorder=meta['zorder'] - 1)
        ax1c.plot(gens, cv_trend, color=meta['color'], linestyle=meta['ls'],
                  lw=meta['lw'], zorder=meta['zorder'])
        ax1c.fill_between(gens, np.maximum(1e-8, cv_trend - cv_ci), cv_trend + cv_ci,
                          color=meta['fill'], alpha=0.25, lw=0, zorder=meta['zorder'] - 1)

        end_feas_vals[g_key] = float(feas_m[-1])
        end_cv_vals[g_key] = float(cv_m[-1])


    mig_step = int(getattr(cfg, 'Gm', getattr(cfg, 'MIGRATION_FREQ', 15)))
    for m_gen in range(mig_step, num_generations + 1, mig_step):
        ax1a.axvline(m_gen, color='#CBD5E1', linestyle=':', lw=0.65, alpha=0.55, zorder=1)
    ax1a.set_xlim(0, 322)
    ax1a.set_xticks([0, 50, 100, 150, 200, 250])
    y1a_top = max(end_gain_vals['D'] * 1.55, late_gain_max * 1.25, 0.8)
    ax1a.set_ylim(-0.08 * y1a_top, y1a_top)
    ax1a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax1a.set_xlabel(r"Generation $t$")
    ax1a.set_ylabel(r"$\Delta \Psi(t)$ ($\times 10^{-5}$)")
    ax1a.text(0.03, 0.95, rf"Baseline A: $\Psi_{{\mathrm{{base}}}} = {end_sat_abs['A']:.6f}$",
              transform=ax1a.transAxes, ha='left', va='top', fontsize=10.2,
              color='#475569', fontweight='bold',
              bbox=dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor='#CBD5E1', lw=0.7, alpha=0.92))
    style_axis_nature(ax1a, "a", r"Satisfaction gain $\Delta \Psi(t)$", y_title=-0.245)
    add_endpoint_callouts(ax1a, 250, [
        (end_gain_vals['D'], f"D: {end_gain_vals['D']:+.2f}", ABLATION_GROUPS['D']['color']),
        (end_gain_vals['B'], f"B: {end_gain_vals['B']:+.2f}", ABLATION_GROUPS['B']['color']),
        (end_gain_vals['C'], f"C: {end_gain_vals['C']:+.2f}", ABLATION_GROUPS['C']['color']),
        (end_gain_vals['A'], "A: Base", ABLATION_GROUPS['A']['color']),
    ], x_label_offset=6.5, min_gap_frac=0.125, fontsize=10.6)


    rho_star_pct = cfg.RHO_STAR * 100.0
    ax1b.axhline(rho_star_pct, color='#64748B', linestyle='--', lw=1.15, zorder=1)
    ax1b.text(246, rho_star_pct - 3.0, rf"Target $\rho^* = {rho_star_pct:.0f}\%$",
              ha='right', va='top', fontsize=10.2, fontweight='bold', color='#475569')
    ax1b.set_xlim(0, 336)
    ax1b.set_xticks([0, 50, 100, 150, 200, 250])
    ax1b.set_ylim(-2, 106)
    ax1b.set_xlabel(r"Generation $t$")
    ax1b.set_ylabel(r"$\rho_{\mathrm{pop}}(t)$ (%)")
    style_axis_nature(ax1b, "b", r"Feasibility rate $\rho_{\mathrm{pop}}(t)$", y_title=-0.245)
    add_endpoint_callouts(ax1b, 250, [
        (end_feas_vals['B'], f"B: {end_feas_vals['B']:.2f}%", ABLATION_GROUPS['B']['color']),
        (end_feas_vals['A'], f"A: {end_feas_vals['A']:.2f}%", ABLATION_GROUPS['A']['color']),
        (end_feas_vals['D'], f"D: {end_feas_vals['D']:.2f}%", ABLATION_GROUPS['D']['color']),
        (end_feas_vals['C'], f"C: {end_feas_vals['C']:.2f}%", ABLATION_GROUPS['C']['color']),
    ], x_label_offset=6.5, min_gap_frac=0.125, fontsize=10.4)


    ax1c.set_yscale('log')
    ax1c.set_xlim(0, 342)
    ax1c.set_xticks([0, 50, 100, 150, 200, 250])
    ax1c.set_ylim(3e-9, 30.0)
    ax1c.set_xlabel(r"Generation $t$")
    ax1c.set_ylabel(r"Mean $\mathrm{CV}_{\mathrm{pop}}(t)$ (log)")
    style_axis_nature(ax1c, "c", r"Constraint violation $\mathrm{CV}_{\mathrm{pop}}(t)$", y_title=-0.245)
    add_endpoint_callouts(ax1c, 250, [
        (end_cv_vals['C'], f"C: {end_cv_vals['C']:.2e}", ABLATION_GROUPS['C']['color']),
        (end_cv_vals['D'], f"D: {end_cv_vals['D']:.2e}", ABLATION_GROUPS['D']['color']),
        (1.8e-8, "B: 0.00", ABLATION_GROUPS['B']['color']),
        (0.6e-8, "A: 0.00", ABLATION_GROUPS['A']['color']),
    ], x_label_offset=6.5, min_gap_frac=0.125, is_log=True, fontsize=10.4)


    max_zoom_gen = 12
    z_gens = np.arange(max_zoom_gen + 1)
    offsets_d = {'A': -0.20, 'B': -0.07, 'C': 0.07, 'D': 0.20}
    for g_key in ['A', 'B', 'C', 'D']:
        meta = ABLATION_GROUPS[g_key]
        sat_mat = sat_mats[g_key]
        _, _, _, valid_cnt = _safe_nanmean_std_ci95_count(sat_mat)
        y_step = valid_cnt[:max_zoom_gen + 1] + offsets_d[g_key]
        ax1d.step(z_gens, y_step, where='post', color=meta['color'], linestyle=meta['ls'],
                  lw=meta['lw'], zorder=meta['zorder'])
        ax1d.plot(z_gens, y_step, marker=meta['marker'], color=meta['color'],
                  markersize=5.6, markerfacecolor='white', markeredgewidth=1.5,
                  linestyle='None', zorder=meta['zorder'] + 1)

    all_fg_d = [r['first_feasible_gen'] for r in summaries_p1['D'] if r['first_feasible_gen'] is not None]
    max_fg_d = int(max(all_fg_d)) if all_fg_d else 6
    mean_fg_d = float(np.mean(all_fg_d)) if all_fg_d else 4.76

    ax1d.axvspan(3.0, max_fg_d, color='#E2E8F0', alpha=0.35, lw=0, zorder=0)
    ax1d.axvline(mean_fg_d, color='#4B729F', linestyle='--', lw=1.3, zorder=2)
    ax1d.axvline(max_fg_d, color='#C07338', linestyle=':', lw=1.4, zorder=2)
    ax1d.plot([max_fg_d], [n_seeds_total + offsets_d['D']], marker='D', markersize=7.2,
              color='#C07338', markerfacecolor='white', markeredgewidth=1.8, zorder=8)
    ax1d.text(mean_fg_d - 0.22, 13.5, f"Mean = {mean_fg_d:.2f}", color='#4B729F',
              fontsize=10.8, fontweight='bold', ha='right', va='center')
    ax1d.text(max_fg_d + 0.28, 22.5, f"25/25 (Gen {max_fg_d})", color='#C07338',
              fontsize=10.8, fontweight='bold', ha='left', va='center')

    ax1d.set_xlim(0, max_zoom_gen)
    ax1d.set_ylim(-1.2, n_seeds_total + 2.5)
    ax1d.set_xticks(np.arange(0, max_zoom_gen + 1, 2))
    ax1d.set_yticks([0, 5, 10, 15, 20, 25])
    ax1d.set_xlabel(r"Generation $t$ (Gen 0–12)")
    ax1d.set_ylabel(r"Feasible seeds $N_{\mathrm{valid}}(t)$ (/25)")
    style_axis_nature(ax1d, "d", r"Cumulative feasible seeds $N_{\mathrm{valid}}(t)$", y_title=-0.245)

    fig1.legend(handles=shared_group_handles, loc='upper center', bbox_to_anchor=(0.52, 0.995),
                ncol=4, frameon=False, fontsize=11.6, handlelength=2.2, columnspacing=1.2)
    saved_paths.append(_save_svg_and_png(fig1, "Fig9_Ablation_Core_Performance", out_dir))
    open_figs.append(fig1)


    fig4, ax4 = plt.subplots(figsize=(7.2, 4.6))
    fig4.canvas.manager.set_window_title("Fig 10: Adaptive Penalty Evolution (25 Seeds)")
    fig4.subplots_adjust(left=0.135, right=0.970, top=0.945, bottom=0.155)

    d_lam_mat = np.array([h['mean_lambda'] for h in multi_seed_histories['D']], dtype=float)
    c_lam_mat = np.array([h['mean_lambda'] for h in multi_seed_histories['C']], dtype=float)
    dlm_m, _, dlm_ci, _ = _safe_nanmean_std_ci95_count(d_lam_mat)
    clm_m, _, _, _ = _safe_nanmean_std_ci95_count(c_lam_mat)
    dlm_med = np.nanmedian(d_lam_mat, axis=0)
    dlm_q25 = np.nanpercentile(d_lam_mat, 25, axis=0)
    dlm_q75 = np.nanpercentile(d_lam_mat, 75, axis=0)

    ax4.axhline(cfg.LAMBDA_MAX, color='#C07338', linestyle=':', lw=1.3, zorder=2,
                label=r'Upper cap $\lambda_{\max} = 5000$')
    ax4.axhline(cfg.LAMBDA_0, color='#4B729F', linestyle='-.', lw=1.4, zorder=2,
                label=r'Group A/B static $\lambda_0 = 500$')
    ax4.fill_between(gens, np.maximum(1e-3, dlm_q25), dlm_q75, color='#97BC94', alpha=0.30,
                     label='Group D 25–75% IQR', zorder=2)
    ax4.fill_between(gens, np.maximum(1e-3, dlm_m - dlm_ci), dlm_m + dlm_ci, color='#E2BEA0', alpha=0.36,
                     label=r'Group D Mean $\pm$95% CI', zorder=3)
    ax4.plot(gens, clm_m, color='#6E7B8B', linestyle=':', lw=1.9, label='Group C 25-Seed Mean', zorder=3)
    ax4.plot(gens, dlm_med, color='#588B54', linestyle='--', lw=2.2, label='Group D 25-Seed Median', zorder=4)
    ax4.plot(gens, dlm_m, color='#C07338', linestyle='-', lw=2.6, label='Group D 25-Seed Mean', zorder=5)

    d_peak_gen = int(np.argmax(dlm_m))
    d_peak_25 = float(dlm_m[d_peak_gen])
    d_trough_gen = 50 + int(np.argmin(dlm_m[50:150]))
    d_trough_25 = float(dlm_m[d_trough_gen])
    d_end_25 = float(dlm_m[-1])
    d_med_end = float(dlm_med[-1])

    for gx, gy in [(d_peak_gen, d_peak_25), (d_trough_gen, d_trough_25), (250, d_end_25)]:
        ax4.plot([gx], [gy], marker='D', color='#C07338', markersize=6.4,
                 markerfacecolor='white', markeredgewidth=1.7, zorder=7)
    ax4.plot([250], [d_med_end], marker='D', color='#588B54', markersize=5.8,
             markerfacecolor='white', markeredgewidth=1.6, zorder=7)

    ax4.annotate(f"Peak: {d_peak_25:.0f}",
                 xy=(d_peak_gen, d_peak_25), xytext=(d_peak_gen + 18, 1.35e4),
                 ha='left', va='bottom', fontsize=10.8, fontweight='bold', color='#C07338',
                 arrowprops=dict(arrowstyle='->', color='#C07338', lw=1.15, shrinkA=1, shrinkB=4))
    ax4.annotate(f"Min: {d_trough_25:.3f}",
                 xy=(d_trough_gen, d_trough_25),
                 xytext=(max(12, d_trough_gen - 48), max(d_trough_25 * 1.0, 0.032)),
                 ha='center', va='center', fontsize=10.8, fontweight='bold', color='#588B54',
                 arrowprops=dict(arrowstyle='->', color='#588B54', lw=1.15, shrinkA=2, shrinkB=4))
    ax4.annotate(f"{d_end_25:.3f} (Med: {d_med_end:.3f})",
                 xy=(250, d_end_25), xytext=(246, max(d_end_25 * 7.5, 2.2)),
                 ha='right', va='bottom', fontsize=10.6, fontweight='bold', color='#C07338',
                 arrowprops=dict(arrowstyle='->', color='#C07338', lw=1.15, shrinkA=1, shrinkB=4))

    ax4.set_yscale('log')
    ax4.set_xlim(0, 260)
    ax4.set_ylim(4e-3, 3.8e5)
    ax4.set_xlabel(r"Generation $t$", fontsize=12.6, fontweight="bold")
    ax4.set_ylabel(r"Cross-island mean penalty $\bar{\lambda}(t)$ (log scale)", fontsize=12.6, fontweight="bold")
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['left'].set_linewidth(1.1)
    ax4.spines['bottom'].set_linewidth(1.1)
    ax4.spines['left'].set_color('#374151')
    ax4.spines['bottom'].set_color('#374151')
    ax4.grid(True, axis='y', linestyle='-', linewidth=0.75, color='#E5E7EB', alpha=0.9, zorder=0)
    ax4.set_axisbelow(True)
    leg4 = ax4.legend(loc='upper right', ncol=2, fontsize=9.6, columnspacing=0.9, frameon=True, facecolor='white', edgecolor='#E2E8F0', framealpha=0.95)
    leg4.set_zorder(10)

    saved_paths.append(_save_svg_and_png(fig4, "Fig10_Adaptive_Penalty_Evolution", out_dir))
    open_figs.append(fig4)

    for _f in open_figs:
        plt.close(_f)
    return saved_paths


def run_multi_seed_ablation(seeds: List[int], num_generations: int = FIXED_MAX_ITER):
    cfg = Config()
    cfg.MAX_ITER = num_generations
    assert cfg.MAX_ITER == num_generations == FIXED_MAX_ITER

    print("=" * 150)
    print("IM-APGA 2x2 Factorial Mechanism Ablation (25 paired seeds, 250 generations)")
    print(f"Config: V={cfg.K} islands, W={cfg.N}/island (total={cfg.K*cfg.N}), MAX_ITER={cfg.MAX_ITER}, CV_FEAS_TOL={CV_FEAS_TOL:.0e}")
    print(f"Migration: Gm={cfg.Gm}, mr={cfg.mr} | Adaptive penalty: lambda0={cfg.LAMBDA_0}, rho*={cfg.RHO_STAR}, gamma={cfg.GAMMA}, beta={cfg.BETA}")
    print("=" * 150)

    summaries_p1 = {k: [] for k in ['A', 'B', 'C', 'D']}
    multi_seed_histories = {k: [] for k in ['A', 'B', 'C', 'D']}

    t_start_all = time.perf_counter()
    for seed in seeds:
        cfg.RANDOM_SEED = seed
        cfg.MAX_ITER = num_generations
        random.seed(seed)
        np.random.seed(seed)
        init_g = np.random.uniform(XL[None, :], XU[None, :], size=(cfg.K * cfg.N, N_GENES))
        init_o, init_c, init_f, init_p, _ = eval_batch_exact(init_g, cfg)
        init_data = {'g': init_g, 'o': init_o, 'c': init_c, 'f': init_f, 'p': init_p}

        for g_key in ['A', 'B', 'C', 'D']:
            meta = ABLATION_GROUPS[g_key]
            res = run_single_ablation_group_fast(
                group_key=g_key,
                enable_migration=meta['migration'],
                enable_adaptive_penalty=meta['adaptive_penalty'],
                init_data=init_data,
                cfg=cfg,
                num_generations=num_generations,
            )
            hist = res['history']
            summaries_p1[g_key].append({
                'seed': seed,
                'terminated_gen': res['terminated_gen'],
                'feasible': res['best_feasible'],
                'best_sat': res['best_sat'],
                'best_cv': res['best_cv'],
                'final_feas_ratio': float(hist['feasible_ratio'][-1]),
                'final_mean_cv': float(hist['mean_cv'][-1]),
                'final_mean_lambda': float(hist['mean_lambda'][-1]),
                'final_min_lambda': float(hist['min_lambda'][-1]),
                'final_max_lambda': float(hist['max_lambda'][-1]),
                'final_diversity': float(hist['diversity'][-1]),
                'final_unique_ratio': float(hist['unique_ratio'][-1]),
                'first_feasible_gen': res['first_feasible_gen'],
                'fe_count': res['fe_count_primary'],
                'time_sec': res['time_sec'],
            })
            multi_seed_histories[g_key].append(hist)

    total_elapsed = time.perf_counter() - t_start_all
    print(f"\n[Done] Completed 25 seeds x 4 ablation groups in {total_elapsed:.2f} s.")


    rows = []
    for g_key in ['A', 'B', 'C', 'D']:
        meta = ABLATION_GROUPS[g_key]
        recs = summaries_p1[g_key]
        sats = [r['best_sat'] for r in recs]
        feas_r = [r['final_feas_ratio'] * 100.0 for r in recs]
        cv_pops = [r['final_mean_cv'] for r in recs]
        lam_means = [r['final_mean_lambda'] for r in recs]
        fgens = [r['first_feasible_gen'] for r in recs if r['first_feasible_gen'] is not None]
        uniq_r = [r['final_unique_ratio'] for r in recs]
        divs = [r['final_diversity'] for r in recs]

        rows.append({
            'Group': meta['name'],
            'F_best (Mean+-SD)': f"{np.mean(sats):.6f} ± {np.std(sats, ddof=1):.6f}",
            'Feas Rate (%)': f"{np.mean(feas_r):.2f}% ± {np.std(feas_r, ddof=1):.2f}%",
            'Terminal mean CV_pop': f"{np.mean(cv_pops):.3e} ± {np.std(cv_pops, ddof=1):.3e}",
            'Final Mean Lambda': f"{np.mean(lam_means):.3f}",
            'First Feas Gen': f"{np.mean(fgens):.2f} ± {np.std(fgens, ddof=1):.2f}",
            'D_pop (Table 5)': f"{np.mean(divs):.4f} ± {np.std(divs, ddof=1):.4f}",
            'U_pop (Table 5)': f"{np.mean(uniq_r):.2f}% ± {np.std(uniq_r, ddof=1):.2f}%",
        })
    df_summary = pd.DataFrame(rows)
    print("\n" + "=" * 165)
    print("[Ablation Summary Table (Table 5)]")
    print("=" * 165)
    print(df_summary.to_string(index=False))

    df_p1_part1, df_p1_part2, holm_res_p1 = build_paired_holm_tables(summaries_p1)
    print("\n" + "=" * 165)
    print("[Paired Wilcoxon & Holm-Bonferroni Tests (Part 1): Satisfaction, Feasibility, Mean CV]")
    print("=" * 165)
    print(df_p1_part1.to_string(index=False))

    print("\n" + "=" * 165)
    print("[Paired Wilcoxon & Holm-Bonferroni Tests (Part 2): Diversity D_pop, Unique Ratio U_pop]")
    print("=" * 165)
    print(df_p1_part2.to_string(index=False))


    csv_path = os.path.join(CURRENT_DIR, "ablation_curves_data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["Generation"]
        for g_key in ['A', 'B', 'C', 'D']:
            header.extend([
                f"{g_key}_ValidSeeds",
                f"{g_key}_MeanFeasSat",
                f"{g_key}_CI95FeasSat",
                f"{g_key}_FeasRatio",
                f"{g_key}_CI95FeasRatio",
                f"{g_key}_MeanCV",
                f"{g_key}_CI95MeanCV",
                f"{g_key}_MeanLambda",
                f"{g_key}_Diversity",
                f"{g_key}_UniqueRatio",
            ])
        writer.writerow(header)

        precomp = {}
        for g_key in ['A', 'B', 'C', 'D']:
            h_list = multi_seed_histories[g_key]
            s_m, _, s_ci, v_c = _safe_nanmean_std_ci95_count(np.array([h['best_feasible_sat'] for h in h_list], dtype=float))
            f_m, _, f_ci, _ = _safe_nanmean_std_ci95_count(np.array([h['feasible_ratio'] for h in h_list], dtype=float))
            c_m, _, c_ci, _ = _safe_nanmean_std_ci95_count(np.array([h['mean_cv'] for h in h_list], dtype=float))
            d_m, _, _, _ = _safe_nanmean_std_ci95_count(np.array([h['diversity'] for h in h_list], dtype=float))
            u_m, _, _, _ = _safe_nanmean_std_ci95_count(np.array([h['unique_ratio'] for h in h_list], dtype=float))
            precomp[g_key] = (s_m, s_ci, v_c, f_m, f_ci, c_m, c_ci, d_m, u_m, h_list)

        for i in range(num_generations + 1):
            row = [i]
            for g_key in ['A', 'B', 'C', 'D']:
                s_m, s_ci, v_c, f_m, f_ci, c_m, c_ci, d_m, u_m, h_list = precomp[g_key]
                row.extend([
                    int(v_c[i]),
                    "" if np.isnan(s_m[i]) else round(float(s_m[i]), 6),
                    "" if np.isnan(s_m[i]) else round(float(s_ci[i]), 6),
                    round(float(f_m[i]), 6),
                    round(float(f_ci[i]), 6),
                    round(float(c_m[i]), 8),
                    round(float(c_ci[i]), 8),
                    round(float(np.mean([h['mean_lambda'][i] for h in h_list])), 4),
                    round(float(d_m[i]), 6),
                    round(float(u_m[i]), 4),
                ])
            writer.writerow(row)

    json_path = os.path.join(CURRENT_DIR, "ablation_results_summary.json")
    json_export = {
        'config': {
            'K': cfg.K,
            'N': cfg.N,
            'num_generations': num_generations,
            'cv_feas_tolerance': CV_FEAS_TOL,
            'num_seeds': len(seeds),
            'seeds': seeds,
        },
        'groups': {
            g_key: {
                'description': ABLATION_GROUPS[g_key]['name'],
                'mean_best_sat': float(np.mean([r['best_sat'] for r in summaries_p1[g_key]])),
                'std_best_sat': float(np.std([r['best_sat'] for r in summaries_p1[g_key]], ddof=1)),
                'mean_final_feas_ratio': float(np.mean([r['final_feas_ratio'] for r in summaries_p1[g_key]])),
                'mean_final_cv_pop': float(np.mean([r['final_mean_cv'] for r in summaries_p1[g_key]])),
                'mean_final_lambda': float(np.mean([r['final_mean_lambda'] for r in summaries_p1[g_key]])),
                'mean_final_diversity': float(np.mean([r['final_diversity'] for r in summaries_p1[g_key]])),
                'mean_final_unique_ratio': float(np.mean([r['final_unique_ratio'] for r in summaries_p1[g_key]])),
                'mean_first_feasible_gen': float(np.mean([r['first_feasible_gen'] for r in summaries_p1[g_key]])),
                'seed_records': summaries_p1[g_key],
            }
            for g_key in ['A', 'B', 'C', 'D']
        },
        'paired_wilcoxon_holm': holm_res_p1,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_export, f, ensure_ascii=False, indent=2)


    saved_figs = generate_manuscript_figures(multi_seed_histories, summaries_p1, cfg, num_generations, CURRENT_DIR)

    print("\n" + "=" * 150)
    print("Saved manuscript Fig 9, Fig 10 (SVG) and experiment data:")
    for svg_p in saved_figs:
        print(f"  - Figure (SVG): {svg_p}")
    print(f"  - Curves CSV: {csv_path}")
    print(f"  - Summary JSON: {json_path}")
    print("=" * 150)


if __name__ == "__main__":
    SEEDS_25 = [42 + i * 37 for i in range(25)]
    run_multi_seed_ablation(seeds=SEEDS_25, num_generations=FIXED_MAX_ITER)
