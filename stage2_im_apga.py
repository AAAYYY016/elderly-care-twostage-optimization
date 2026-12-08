# -*- coding: utf-8 -*-
import os
import csv
import json
import copy
import math
import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class Config:

    RANDOM_SEED: int = 42
    UNIFORM_PRICING: bool = False
    COVERAGE_MODE: str = "nearest"
    COVERAGE_FILE: Optional[str] = None


    SERVICE_PRICE_RATIOS: dict = field(default_factory=lambda: {
        0: (0.1, 0.7),
        1: (0.1, 0.7),
        2: (1.3, 6.0),
        3: (1.3, 6.0),
        4: (0.1, 0.7),
    })


    PROFIT_RATE_MIN: float = 0.00
    PROFIT_RATE_LIMIT: float = 0.08


    SUBSIDY_PER_TRIP: float = 2.0
    SUBSIDY_DAILY_CAP: dict = field(default_factory=lambda: {1: 1000.0, 2: 1800.0, 3: 2600.0})


    IN_STATION_LOAD_FACTOR: float = 0.87


    CONSUME_RATIO: dict = field(default_factory=lambda: {
        'Independent': 0.20, 'Semi-disabled': 0.25, 'Disabled': 0.30
    })


    K: int = 7
    N: int = 160
    Gm: int = 15
    mr: float = 0.17
    LAMBDA_0: float = 500.0
    RHO_STAR: float = 0.35
    GAMMA: float = 1.5
    BETA: float = 2.0
    LAMBDA_MIN: float = 1e-2
    LAMBDA_MAX: float = 5e3
    LAMBDA_ADJUST_PERIOD: int = 5

    MAX_ITER: int = 250
    CV_FEAS_TOL: float = 1e-12
    STALL_MAX: int = 80
    PC: float = 0.90
    Pm: float = 0.30
    TOURNAMENT_SIZE: int = 3
    SBX_ETA: float = 20.0
    POLY_ETA: float = 20.0
    CONVERGE_TOL: float = 1e-5


COMMUNITIES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
N_COMMUNITIES = len(COMMUNITIES)


STATION_SCHEME = [0, 0, 1, 3, 0, 0, 3, 0, 0, 0]
STATION_PARAMS = {
    1: {'build_cost': 18.0, 'daily_fixed': 2000.0, 'daily_cap': 1000,
        'monthly_cap': 30000, 'annual_depreciation': 0.9},
    2: {'build_cost': 32.0, 'daily_fixed': 3200.0, 'daily_cap': 2000,
        'monthly_cap': 60000, 'annual_depreciation': 1.6},
    3: {'build_cost': 45.0, 'daily_fixed': 4400.0, 'daily_cap': 3000,
        'monthly_cap': 90000, 'annual_depreciation': 2.25},
}
STATION_LOCATIONS = [COMMUNITIES[i] for i, s in enumerate(STATION_SCHEME) if s > 0]
STATION_SIZES = [STATION_SCHEME[i] for i, s in enumerate(STATION_SCHEME) if s > 0]
N_STATIONS = len(STATION_LOCATIONS)


ELDERLY_DATA = {
    'A': {'Independent': 523, 'Semi-disabled': 151, 'Disabled': 114, 'income': 3400.0, 'total': 788},
    'B': {'Independent': 437, 'Semi-disabled': 130, 'Disabled': 106, 'income': 3100.0, 'total': 673},
    'C': {'Independent': 670, 'Semi-disabled': 199, 'Disabled': 149, 'income': 3800.0, 'total': 1018},
    'D': {'Independent': 393, 'Semi-disabled': 116, 'Disabled': 94,  'income': 2900.0, 'total': 603},
    'E': {'Independent': 570, 'Semi-disabled': 169, 'Disabled': 130, 'income': 3500.0, 'total': 869},
    'F': {'Independent': 346, 'Semi-disabled': 101, 'Disabled': 75,  'income': 2700.0, 'total': 522},
    'G': {'Independent': 629, 'Semi-disabled': 185, 'Disabled': 143, 'income': 3600.0, 'total': 957},
    'H': {'Independent': 415, 'Semi-disabled': 123, 'Disabled': 91,  'income': 3000.0, 'total': 629},
    'I': {'Independent': 535, 'Semi-disabled': 160, 'Disabled': 120, 'income': 3300.0, 'total': 815},
    'J': {'Independent': 481, 'Semi-disabled': 141, 'Disabled': 104, 'income': 3200.0, 'total': 726},
}


DEMAND_PER_CAPITA = {
    'Independent':   np.array([14.0,  8.0,  0.0, 2.0, 0.0, 0.15]),
    'Semi-disabled': np.array([20.0, 14.0,  6.0, 4.0, 2.0, 1.00]),
    'Disabled':   np.array([22.0, 18.0, 12.0, 6.0, 4.0, 3.00]),
}

SERVICE_NAMES = ['Meal assistance', 'Day care', 'Home-based nursing', 'Rehabilitation physiotherapy', 'Bathing assistance', 'Emergency rescue']
N_SERVICES = len(SERVICE_NAMES)
BASE_PRICE = np.array([10.0, 20.0, 30.0, 28.0, 25.0, 0.0])
DIRECT_COST = np.array([8.0, 16.0, 24.0, 23.0, 20.0, 8.0])
PAID_IDX = [0, 1, 2, 3, 4]
EMERGENCY_IDX = 5

DISTANCE_MATRIX = {
    'A': {'A': 0, 'B': 600, 'C': 1200, 'D': 900, 'E': 1500, 'F': 1800, 'G': 1300, 'H': 700, 'I': 1100, 'J': 500},
    'B': {'A': 600, 'B': 0, 'C': 800, 'D': 500, 'E': 1100, 'F': 1400, 'G': 900, 'H': 400, 'I': 700, 'J': 300},
    'C': {'A': 1200, 'B': 800, 'C': 0, 'D': 700, 'E': 600, 'F': 900, 'G': 500, 'H': 900, 'I': 600, 'J': 700},
    'D': {'A': 900, 'B': 500, 'C': 700, 'D': 0, 'E': 800, 'F': 1100, 'G': 600, 'H': 300, 'I': 500, 'J': 400},
    'E': {'A': 1500, 'B': 1100, 'C': 600, 'D': 800, 'E': 0, 'F': 500, 'G': 400, 'H': 1000, 'I': 500, 'J': 800},
    'F': {'A': 1800, 'B': 1400, 'C': 900, 'D': 1100, 'E': 500, 'F': 0, 'G': 500, 'H': 1200, 'I': 700, 'J': 1100},
    'G': {'A': 1300, 'B': 900, 'C': 500, 'D': 600, 'E': 400, 'F': 500, 'G': 0, 'H': 800, 'I': 400, 'J': 600},
    'H': {'A': 700, 'B': 400, 'C': 900, 'D': 300, 'E': 1000, 'F': 1200, 'G': 800, 'H': 0, 'I': 600, 'J': 300},
    'I': {'A': 1100, 'B': 700, 'C': 600, 'D': 500, 'E': 500, 'F': 700, 'G': 400, 'H': 600, 'I': 0, 'J': 400},
    'J': {'A': 500, 'B': 300, 'C': 700, 'D': 400, 'E': 800, 'F': 1100, 'G': 600, 'H': 300, 'I': 400, 'J': 0},
}


def get_s1(d: float) -> float:
    if d <= 300: return 1.00
    if d <= 500: return 0.90
    if d <= 650: return 0.75
    if d <= 1000: return 0.60
    return 0.0


def get_s2(u: float) -> float:
    if u <= 0.60: return 1.00
    if u <= 0.75: return 0.93
    if u <= 0.85: return 0.85
    if u <= 0.95: return 0.72
    return 0.60


def get_s3(price: float, base: float) -> float:
    if base <= 1e-9: return 1.00
    r = (price - base) / base
    if r <= 0.0: return 1.00
    if r <= 0.10: return 0.90
    if r <= 0.20: return 0.75
    return 0.60


RELAX_MAX_ITER = 60
RELAX_TOL = 1e-9
_RELAX_STAT: Dict[str, int] = {}


SAFE_CAPACITY_RATIO = 0.945
OVERLOAD_HARD_RATIO = 1.5
APPLY_SAFE_CAPACITY = True


def _loads_close(a: Dict[str, float], b: Dict[str, float], tol: float) -> bool:

    for k, va in a.items():
        vb = b.get(k, 0.0)
        if abs(va - vb) > tol * max(1.0, abs(va), abs(vb)):
            return False
    return True


def determine_coverage(cfg: Config) -> Dict[str, str]:

    if cfg.COVERAGE_MODE == "file" and cfg.COVERAGE_FILE and os.path.exists(cfg.COVERAGE_FILE):
        assignment = {}
        with open(cfg.COVERAGE_FILE, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                assignment[row['Community']] = row['Station']
        return assignment

    assignment = {}
    for comm in COMMUNITIES:
        best = None
        best_dist = float('inf')
        best_size = -1
        for st_loc, st_size in zip(STATION_LOCATIONS, STATION_SIZES):
            dist = DISTANCE_MATRIX[comm][st_loc]
            if dist <= 1000:
                if dist < best_dist or (dist == best_dist and st_size > best_size):
                    best_dist = dist
                    best_size = st_size
                    best = st_loc
        if best is None:
            raise ValueError(f"Community {comm} has no reachable station within 1000 m!")
        assignment[comm] = best
    return assignment


_STATIC_CACHE = {}

def _get_static_arrays(assignment: Dict[str, str], cfg: Config):
    key = (tuple( sorted(assignment.items()) ), cfg.UNIFORM_PRICING, cfg.IN_STATION_LOAD_FACTOR)
    if key in _STATIC_CACHE:
        return _STATIC_CACHE[key]

    comm_st_idx = np.array([STATION_LOCATIONS.index(assignment[c]) for c in COMMUNITIES])
    comm_s1 = np.array([get_s1(DISTANCE_MATRIX[c][assignment[c]]) for c in COMMUNITIES], dtype=float)
    comm_pop = np.array([ELDERLY_DATA[c]['total'] for c in COMMUNITIES], dtype=float)
    total_pop = float(np.sum(comm_pop))

    etypes = ['Independent', 'Semi-disabled', 'Disabled']
    theory_paid = np.zeros((10, 3, 5), dtype=float)
    theory_emerg_sum = np.zeros((10, 1), dtype=float)
    group_limit = np.zeros((10, 3), dtype=float)
    for ci, c in enumerate(COMMUNITIES):
        inc = ELDERLY_DATA[c]['income']
        for ei, et in enumerate(etypes):
            nppl = ELDERLY_DATA[c][et]
            th = DEMAND_PER_CAPITA[et] * nppl
            theory_paid[ci, ei] = th[:5]
            theory_emerg_sum[ci, 0] += round(th[5])
            group_limit[ci, ei] = inc * cfg.CONSUME_RATIO[et] * nppl

    st_comm_mat = np.zeros((3, 10), dtype=float)
    for ci, si in enumerate(comm_st_idx):
        st_comm_mat[si, ci] = 1.0

    st_caps = np.array([STATION_PARAMS[sz]['monthly_cap'] for sz in STATION_SIZES], dtype=float)
    st_op_costs = np.array([STATION_PARAMS[sz]['annual_depreciation'] * 10000.0 + STATION_PARAMS[sz]['daily_fixed'] * 365.0 for sz in STATION_SIZES], dtype=float)
    st_sub_caps = np.array([cfg.SUBSIDY_DAILY_CAP[sz] * 365.0 for sz in STATION_SIZES], dtype=float)

    val = (comm_st_idx, comm_s1, comm_pop, total_pop, theory_paid, theory_emerg_sum, group_limit, st_comm_mat, st_caps, st_op_costs, st_sub_caps)
    _STATIC_CACHE[key] = val
    return val


def compute_budget_demand(prices: np.ndarray, assignment: Dict[str, str], cfg: Config) -> Dict[str, np.ndarray]:

    comm_prices = {}
    for comm in COMMUNITIES:
        st = assignment[comm]
        if cfg.UNIFORM_PRICING:
            comm_prices[comm] = prices
        else:
            idx = STATION_LOCATIONS.index(st)
            comm_prices[comm] = prices[idx * 5:(idx + 1) * 5]

    budget_demand = {c: np.zeros(N_SERVICES, dtype=float) for c in COMMUNITIES}
    for comm in COMMUNITIES:
        income = ELDERLY_DATA[comm]['income']
        p = comm_prices[comm]
        for etype in ['Independent', 'Semi-disabled', 'Disabled']:
            n_people = ELDERLY_DATA[comm][etype]
            if n_people <= 0:
                continue
            theory = DEMAND_PER_CAPITA[etype] * n_people
            cost_theory = sum(theory[j] * p[j] for j in PAID_IDX)
            group_limit = income * cfg.CONSUME_RATIO[etype] * n_people

            if cost_theory > group_limit + 1e-9:
                ratio = group_limit / cost_theory
                for j in PAID_IDX:
                    budget_demand[comm][j] += round(theory[j] * ratio)
            else:
                for j in PAID_IDX:
                    budget_demand[comm][j] += round(theory[j])
            budget_demand[comm][EMERGENCY_IDX] += round(theory[EMERGENCY_IDX])

    return budget_demand


def compute_actual_demand(prices: np.ndarray, assignment: Dict[str, str], cfg: Config):


    budget_demand = compute_budget_demand(prices, assignment, cfg)

    prev_monthly_loads = {st: 0.0 for st in STATION_LOCATIONS}
    station_monthly_actual = {st: 0.0 for st in STATION_LOCATIONS}
    station_U = {st: 0.0 for st in STATION_LOCATIONS}
    station_S2 = {st: 1.0 for st in STATION_LOCATIONS}
    station_s3 = {st: 1.0 for st in STATION_LOCATIONS}
    comm_satisfaction = {c: 1.0 for c in COMMUNITIES}
    actual_demand = {c: budget_demand[c].copy() for c in COMMUNITIES}


    hist_loads: List[Dict[str, float]] = []
    hist_demands: List[Dict[str, np.ndarray]] = []
    hist_sats: List[Dict[str, float]] = []
    relaxation_status = "max_iter"

    def _branch_sat(loads: Dict[str, float], demands: Dict[str, np.ndarray],
                    sats: Dict[str, float]) -> float:

        tot = sum(ELDERLY_DATA[c]['total'] for c in COMMUNITIES)
        if tot <= 0:
            return 0.0
        return sum(sats[c] * ELDERLY_DATA[c]['total'] for c in COMMUNITIES) / tot

    for _step in range(RELAX_MAX_ITER):
        for st in STATION_LOCATIONS:
            cap = STATION_PARAMS[STATION_SIZES[STATION_LOCATIONS.index(st)]]['monthly_cap']
            U = prev_monthly_loads[st] / cap if cap > 0 else 0.0
            station_U[st] = U
            station_S2[st] = get_s2(U)


        if cfg.UNIFORM_PRICING:
            s3_per_service = [get_s3(prices[j], BASE_PRICE[j]) for j in PAID_IDX] + [1.0]
            total_all = sum(np.sum(actual_demand[c]) for c in COMMUNITIES)
            svc_weights = [sum(actual_demand[c][j] for c in COMMUNITIES) for j in range(N_SERVICES)]
            global_s3 = sum(w * s3_per_service[j] for j, w in enumerate(svc_weights)) / total_all if total_all > 0 else 1.0
            station_s3 = {st: global_s3 for st in STATION_LOCATIONS}
        else:
            for i, st in enumerate(STATION_LOCATIONS):
                p = prices[i * 5:(i + 1) * 5]
                s3_list = [get_s3(p[j], BASE_PRICE[j]) for j in PAID_IDX] + [1.0]
                svc_weights = [sum(actual_demand[c][j] for c in COMMUNITIES if assignment[c] == st)
                               for j in range(N_SERVICES)]
                total_w = sum(svc_weights)
                station_s3[st] = sum(w * s3_list[j] for j, w in enumerate(svc_weights)) / total_w if total_w > 0 else 1.0

        station_monthly_actual = {st: 0.0 for st in STATION_LOCATIONS}
        for comm in COMMUNITIES:
            st = assignment[comm]
            s1 = get_s1(DISTANCE_MATRIX[comm][st])
            s2 = station_S2[st]
            s3 = station_s3[st]
            S = max(0.6, min(1.0, 0.2 * s1 + 0.3 * s2 + 0.5 * s3))
            comm_satisfaction[comm] = S

            actual_demand[comm] = budget_demand[comm] * S
            station_monthly_actual[st] += float(np.sum(actual_demand[comm])) * cfg.IN_STATION_LOAD_FACTOR


        if _step > 0 and _loads_close(station_monthly_actual, prev_monthly_loads, RELAX_TOL):
            relaxation_status = "converged@%d" % (_step + 1)
            break

        if len(hist_loads) >= 2 and _loads_close(station_monthly_actual, hist_loads[-2], RELAX_TOL):
            alt = [(hist_loads[-2], hist_demands[-2], hist_sats[-2]),
                   (hist_loads[-1], hist_demands[-1], hist_sats[-1])]
            pick = min(alt, key=lambda c: _branch_sat(c[0], c[1], c[2]))
            station_monthly_actual = dict(pick[0])
            actual_demand = {k: v.copy() for k, v in pick[1].items()}
            comm_satisfaction = dict(pick[2])
            relaxation_status = "oscillation@%d" % (_step + 1)
            break

        hist_loads.append(dict(station_monthly_actual))
        hist_demands.append({k: v.copy() for k, v in actual_demand.items()})
        hist_sats.append(dict(comm_satisfaction))
        prev_monthly_loads = station_monthly_actual.copy()

    _RELAX_STAT[relaxation_status.split("@")[0]] = _RELAX_STAT.get(relaxation_status.split("@")[0], 0) + 1


    for st in STATION_LOCATIONS:
        cap = STATION_PARAMS[STATION_SIZES[STATION_LOCATIONS.index(st)]]['monthly_cap']
        station_U[st] = station_monthly_actual[st] / cap if cap > 0 else 0.0
        station_S2[st] = get_s2(station_U[st])


    if APPLY_SAFE_CAPACITY:
        for st in STATION_LOCATIONS:
            cap = STATION_PARAMS[STATION_SIZES[STATION_LOCATIONS.index(st)]]['monthly_cap']
            cap_safe = cap * SAFE_CAPACITY_RATIO
            if cap_safe > 0 and station_monthly_actual[st] > cap_safe:
                ratio = station_monthly_actual[st] / cap_safe
                for c in COMMUNITIES:
                    if assignment.get(c) == st:
                        comm_satisfaction[c] = comm_satisfaction[c] / ratio
                        if ratio > OVERLOAD_HARD_RATIO:
                            comm_satisfaction[c] = min(comm_satisfaction[c], 0.1)

    return actual_demand, station_monthly_actual, comm_satisfaction, station_S2, station_U, station_s3


def calculate_financials(prices: np.ndarray, assignment: Dict[str, str],
                         actual_demand: Dict[str, np.ndarray], cfg: Config):

    station_svc_actual = {st: np.zeros(N_SERVICES, dtype=float) for st in STATION_LOCATIONS}
    for comm, st in assignment.items():
        station_svc_actual[st] += actual_demand[comm]

    annual_profit = {}
    annual_subsidy = {}
    profit_rate = {}

    for i, st in enumerate(STATION_LOCATIONS):
        size = STATION_SIZES[i]
        params = STATION_PARAMS[size]
        if cfg.UNIFORM_PRICING:
            st_prices = np.concatenate([prices, [0.0]])
        else:
            offset = i * 5
            st_prices = np.concatenate([prices[offset:offset + 5], [0.0]])

        monthly_revenue = sum(station_svc_actual[st][j] * st_prices[j] for j in PAID_IDX)
        monthly_direct_cost = sum(station_svc_actual[st][j] * DIRECT_COST[j] for j in range(N_SERVICES))
        profit = (monthly_revenue - monthly_direct_cost) * 12.0

        monthly_subsidy_raw = sum(station_svc_actual[st][j] * cfg.SUBSIDY_PER_TRIP for j in PAID_IDX)
        annual_subsidy_raw = monthly_subsidy_raw * 12.0
        subsidy_cap = cfg.SUBSIDY_DAILY_CAP[size] * 365.0
        subsidy = min(annual_subsidy_raw, subsidy_cap)

        op_cost = params['annual_depreciation'] * 10000.0 + params['daily_fixed'] * 365.0
        rate = (profit + subsidy - op_cost) / op_cost if op_cost > 0 else 0.0

        annual_profit[st] = profit
        annual_subsidy[st] = subsidy
        profit_rate[st] = rate

    return annual_profit, annual_subsidy, profit_rate, station_svc_actual


class Individual:
    def __init__(self, genes: np.ndarray):
        self.genes = genes.copy()
        self.fitness = None
        self.obj_val = None
        self.cv_val = None
        self.raw_cv = None
        self.is_feasible = False
        self.profit_rates = None
        self.comm_satisfaction = None
        self.station_utilization = None
        self.station_s2 = None
        self.station_s3 = None


def clone_individual(ind: Individual) -> Individual:
    new_ind = Individual(ind.genes)
    new_ind.fitness = ind.fitness
    new_ind.obj_val = ind.obj_val
    new_ind.cv_val = ind.cv_val
    new_ind.raw_cv = ind.raw_cv
    new_ind.is_feasible = ind.is_feasible
    new_ind.profit_rates = ind.profit_rates
    new_ind.comm_satisfaction = ind.comm_satisfaction
    new_ind.station_utilization = ind.station_utilization
    new_ind.station_s2 = ind.station_s2
    new_ind.station_s3 = ind.station_s3
    return new_ind


class Island:
    def __init__(self, pop_size: int, lambda_init: float, n_genes: int, bounds):
        self.population: List[Individual] = []
        self.penalty_factor = lambda_init
        self.best_history = []
        for _ in range(pop_size):
            genes = np.array([random.uniform(b[0], b[1]) for b in bounds])
            self.population.append(Individual(genes))


def initialize_bounds(cfg: Config) -> Tuple[int, List[Tuple[float, float]]]:

    n_genes = 5 if cfg.UNIFORM_PRICING else N_STATIONS * 5
    bounds = []
    n_blocks = 1 if cfg.UNIFORM_PRICING else N_STATIONS
    for _ in range(n_blocks):
        for j in PAID_IDX:
            ratio_low, ratio_high = cfg.SERVICE_PRICE_RATIOS[j]
            low = max(BASE_PRICE[j] * ratio_low, DIRECT_COST[j] * 0.8)
            high = BASE_PRICE[j] * ratio_high
            bounds.append((low, high))
    return n_genes, bounds


def evaluate_batch_fast(inds: List[Individual], assignment: Dict[str, str], cfg: Config, lam: float = 0.0):

    if not inds:
        return
    comm_st_idx, comm_s1, comm_pop, total_pop, theory_paid, theory_emerg_sum, group_limit, st_comm_mat, st_caps, st_op_costs, st_sub_caps = _get_static_arrays(assignment, cfg)
    P = len(inds)
    genes_mat = np.array([ind.genes for ind in inds], dtype=float)
    if cfg.UNIFORM_PRICING:
        p_mat = np.repeat(genes_mat[:, None, :], 3, axis=1)
    else:
        p_mat = genes_mat.reshape(P, 3, 5)

    comm_p = p_mat[:, comm_st_idx, :]
    cost_theory = np.einsum('cej,pcj->pce', theory_paid, comm_p)
    over_mask = cost_theory > (group_limit[None, :, :] + 1e-9)
    ratio = np.where(over_mask, group_limit[None, :, :] / np.maximum(cost_theory, 1e-12), 1.0)
    budget_paid = np.sum(np.rint(theory_paid[None, :, :, :] * ratio[:, :, :, None]), axis=2)
    budget_emerg = np.broadcast_to(theory_emerg_sum[None, :, :], (P, 10, 1))
    budget_dem = np.concatenate([budget_paid, budget_emerg], axis=2)

    r_mat = (p_mat - BASE_PRICE[:5][None, None, :]) / BASE_PRICE[:5][None, None, :]
    s3_paid = np.where(r_mat <= 0.0, 1.00, np.where(r_mat <= 0.10, 0.90, np.where(r_mat <= 0.20, 0.75, 0.60)))
    s3_all = np.concatenate([s3_paid, np.ones((P, 3, 1))], axis=2)

    prev_loads = np.zeros((P, 3), dtype=float)
    actual_dem = budget_dem.copy()
    comm_S = np.ones((P, 10), dtype=float)
    st_S2 = np.ones((P, 3), dtype=float)
    st_s3 = np.ones((P, 3), dtype=float)


    prev2_loads = None
    prev2_actual = None
    prev2_cs = None
    relax_status = "max_iter"
    osc_mask = np.zeros(P, dtype=bool)

    for _step in range(RELAX_MAX_ITER):
        st_U = prev_loads / st_caps[None, :]
        st_S2 = np.where(st_U <= 0.60, 1.00, np.where(st_U <= 0.75, 0.93, np.where(st_U <= 0.85, 0.85, np.where(st_U <= 0.95, 0.72, 0.60))))
        if cfg.UNIFORM_PRICING:
            all_w = np.sum(actual_dem, axis=1)
            g_s3 = np.sum(all_w * s3_all[:, 0, :], axis=1) / np.maximum(np.sum(all_w, axis=1), 1e-12)
            st_s3 = np.repeat(g_s3[:, None], 3, axis=1)
        else:
            st_svc_w = np.einsum('sc,pcj->psj', st_comm_mat, actual_dem)
            st_s3 = np.sum(st_svc_w * s3_all, axis=2) / np.maximum(np.sum(st_svc_w, axis=2), 1e-12)
        comm_S = np.clip(0.2 * comm_s1[None, :] + 0.3 * st_S2[:, comm_st_idx] + 0.5 * st_s3[:, comm_st_idx], 0.6, 1.0)
        actual_dem = budget_dem * comm_S[:, :, None]
        new_loads = np.sum(np.einsum('sc,pcj->psj', st_comm_mat, actual_dem), axis=2) * cfg.IN_STATION_LOAD_FACTOR


        if _step > 0:
            rel = np.abs(new_loads - prev_loads) / np.maximum(np.maximum(np.abs(new_loads), np.abs(prev_loads)), 1.0)
            conv = rel.max(axis=1) <= RELAX_TOL
            osc = np.zeros(P, dtype=bool)
            if prev2_loads is not None:
                rel2 = np.abs(new_loads - prev2_loads) / np.maximum(np.maximum(np.abs(new_loads), np.abs(prev2_loads)), 1.0)
                osc = (rel2.max(axis=1) <= RELAX_TOL) & ~conv
            if bool((conv | osc).all()):
                if bool(osc.any()) and prev2_loads is not None:

                    sat2 = np.sum(prev2_cs * comm_pop[None, :], axis=1) / total_pop
                    sat1 = np.sum(comm_S * comm_pop[None, :], axis=1) / total_pop
                    take2 = osc & (sat2 < sat1)
                    new_loads[take2] = prev2_loads[take2]
                    actual_dem[take2] = prev2_actual[take2]
                    comm_S[take2] = prev2_cs[take2]
                    osc_mask = osc
                    relax_status = "oscillation@%d" % (_step + 1)
                else:
                    relax_status = "converged@%d" % (_step + 1)
                prev_loads = new_loads
                break

        prev2_loads, prev2_actual, prev2_cs = prev_loads, actual_dem, comm_S
        prev_loads = new_loads


    if relax_status.startswith("oscillation"):
        _RELAX_STAT['oscillation'] = _RELAX_STAT.get('oscillation', 0) + int(osc_mask.sum())
        _RELAX_STAT['converged'] = _RELAX_STAT.get('converged', 0) + int(P - osc_mask.sum())
    else:
        _RELAX_STAT[relax_status.split("@")[0]] = _RELAX_STAT.get(relax_status.split("@")[0], 0) + P

    st_svc = np.einsum('sc,pcj->psj', st_comm_mat, actual_dem)
    st_U = prev_loads / st_caps[None, :]
    st_S2 = np.where(st_U <= 0.60, 1.00, np.where(st_U <= 0.75, 0.93, np.where(st_U <= 0.85, 0.85, np.where(st_U <= 0.95, 0.72, 0.60))))
    obj_vals = -np.sum(comm_S * comm_pop[None, :], axis=1) / total_pop


    if APPLY_SAFE_CAPACITY:
        cap_safe_v = st_caps * SAFE_CAPACITY_RATIO
        over_v = (cap_safe_v[None, :] > 0) & (prev_loads > cap_safe_v[None, :])
        ratio_v = np.where(over_v, prev_loads / np.maximum(cap_safe_v[None, :], 1e-9), 1.0)
        comm_S = comm_S / ratio_v[:, comm_st_idx]
        hard_v = ratio_v > OVERLOAD_HARD_RATIO
        if bool(hard_v.any()):
            comm_S = np.where(hard_v[:, comm_st_idx], np.minimum(comm_S, 0.1), comm_S)
        obj_vals = -np.sum(comm_S * comm_pop[None, :], axis=1) / total_pop

    m_rev = np.sum(st_svc[:, :, :5] * p_mat, axis=2)
    m_cost = np.sum(st_svc * DIRECT_COST[None, None, :], axis=2)
    profit = (m_rev - m_cost) * 12.0
    sub_raw = np.sum(st_svc[:, :, :5], axis=2) * cfg.SUBSIDY_PER_TRIP * 12.0
    sub = np.minimum(sub_raw, st_sub_caps[None, :])
    pr = (profit + sub - st_op_costs[None, :]) / st_op_costs[None, :]
    raw_cvs = np.sum(np.maximum(0.0, pr - cfg.PROFIT_RATE_LIMIT) + np.maximum(0.0, cfg.PROFIT_RATE_MIN - pr), axis=1)
    cv_vals = np.where(raw_cvs / float(N_STATIONS) <= cfg.CV_FEAS_TOL, 0.0, raw_cvs / float(N_STATIONS))

    for i, ind in enumerate(inds):
        ind.obj_val = float(obj_vals[i])
        ind.raw_cv = float(raw_cvs[i])
        ind.cv_val = float(cv_vals[i])
        ind.is_feasible = ind.cv_val <= cfg.CV_FEAS_TOL
        ind.fitness = ind.obj_val if ind.is_feasible else (ind.obj_val + lam * ind.cv_val)
        ind.profit_rates = {STATION_LOCATIONS[s]: float(pr[i, s]) for s in range(N_STATIONS)}
        ind.comm_satisfaction = {COMMUNITIES[c]: float(comm_S[i, c]) for c in range(N_COMMUNITIES)}
        ind.station_utilization = {STATION_LOCATIONS[s]: float(st_U[i, s]) for s in range(N_STATIONS)}
        ind.station_s2 = {STATION_LOCATIONS[s]: float(st_S2[i, s]) for s in range(N_STATIONS)}
        ind.station_s3 = {STATION_LOCATIONS[s]: float(st_s3[i, s]) for s in range(N_STATIONS)}


def evaluate(ind: Individual, assignment: Dict[str, str], cfg: Config, lam: float = 0.0):

    evaluate_batch_fast([ind], assignment, cfg, lam)
    return -ind.obj_val


def dominates_in_island(ind1: Individual, ind2: Individual) -> bool:
    if ind1.fitness != ind2.fitness:
        return ind1.fitness < ind2.fitness
    if ind1.cv_val != ind2.cv_val:
        return ind1.cv_val < ind2.cv_val
    return ind1.obj_val < ind2.obj_val


def _select_top_n_with_feasible_elite(pool: List[Individual], n_keep: int) -> List[Individual]:
    ordered = sorted(pool, key=lambda ind: (ind.fitness, ind.cv_val, ind.obj_val))
    feas_pool = [ind for ind in pool if ind.is_feasible]
    if not feas_pool:
        return ordered[:n_keep]
    best_elite = min(feas_pool, key=lambda ind: ind.obj_val)
    kept = [best_elite]
    for ind in ordered:
        if ind is not best_elite:
            kept.append(ind)
            if len(kept) == n_keep:
                break
    return kept


def tournament_selection(pop: List[Individual], k: int, tsize: int) -> List[Individual]:
    selected = []
    for _ in range(k):
        contestants = random.sample(pop, min(tsize, len(pop)))
        winner = contestants[0]
        for c in contestants[1:]:
            if dominates_in_island(c, winner):
                winner = c
        selected.append(clone_individual(winner))
    return selected


def sbx_crossover(parents: List[Individual], eta: float, bounds, pc: float = 0.9) -> List[Individual]:
    if len(parents) < 2:
        return parents
    offspring = []
    for i in range(0, len(parents) - 1, 2):
        p1, p2 = parents[i], parents[i + 1]
        c1, c2 = p1.genes.copy(), p2.genes.copy()
        for j in range(len(c1)):
            if random.random() < pc and abs(p1.genes[j] - p2.genes[j]) > 1e-14:
                y1, y2 = sorted([p1.genes[j], p2.genes[j]])
                beta = 1.0 + (2.0 * (y1 - bounds[j][0]) / (y2 - y1))
                alpha = 2.0 - beta ** (-(eta + 1.0))
                u = random.random()
                if u <= 1.0 / alpha:
                    beta_q = (u * alpha) ** (1.0 / (eta + 1.0))
                else:
                    beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
                c1[j] = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))

                beta = 1.0 + (2.0 * (bounds[j][1] - y2) / (y2 - y1))
                alpha = 2.0 - beta ** (-(eta + 1.0))
                if u <= 1.0 / alpha:
                    beta_q = (u * alpha) ** (1.0 / (eta + 1.0))
                else:
                    beta_q = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
                c2[j] = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))

                c1[j] = np.clip(c1[j], bounds[j][0], bounds[j][1])
                c2[j] = np.clip(c2[j], bounds[j][0], bounds[j][1])
        offspring.append(Individual(c1))
        offspring.append(Individual(c2))
    if len(parents) % 2 == 1:
        offspring.append(clone_individual(parents[-1]))
    return offspring


def polynomial_mutation(offspring: List[Individual], bounds, Pm: float, eta: float) -> List[Individual]:
    for ind in offspring:
        for j in range(len(ind.genes)):
            if random.random() < Pm:
                x, xl, xu = ind.genes[j], bounds[j][0], bounds[j][1]
                delta1 = (x - xl) / (xu - xl)
                delta2 = (xu - x) / (xu - xl)
                u = random.random()
                mut_pow = 1.0 / (eta + 1.0)
                if u <= 0.5:
                    xy = 1.0 - delta1
                    val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta + 1.0))
                    delta_q = val ** mut_pow - 1.0
                else:
                    xy = 1.0 - delta2
                    val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta + 1.0))
                    delta_q = 1.0 - val ** mut_pow
                ind.genes[j] = np.clip(x + delta_q * (xu - xl), xl, xu)
    return offspring


def elitism_selection(current: List[Individual], offspring: List[Individual], N: int) -> List[Individual]:
    return _select_top_n_with_feasible_elite(current + offspring, N)


def update_adaptive_penalty(island: Island, generation: int, cfg: Config):
    feasible_count = sum(1 for ind in island.population if ind.is_feasible)
    rho_k = feasible_count / len(island.population) if island.population else 0.0
    progress_term = 1.0 + cfg.GAMMA * (generation / float(cfg.MAX_ITER))
    exp_term = math.exp(cfg.BETA * (cfg.RHO_STAR - rho_k))
    new_lambda = island.penalty_factor * progress_term * exp_term
    island.penalty_factor = float(np.clip(new_lambda, cfg.LAMBDA_MIN, cfg.LAMBDA_MAX))

    for ind in island.population:
        ind.fitness = ind.obj_val if ind.is_feasible else (ind.obj_val + island.penalty_factor * ind.cv_val)


def select_migrants(islands: List[Island], mr: float, N: int) -> Dict[int, List[Individual]]:
    n_mig = max(1, int(round(N * mr)))
    migrants = {}
    for k, island in enumerate(islands):
        selected = _select_top_n_with_feasible_elite(island.population, n_mig)
        migrants[k] = [clone_individual(ind) for ind in selected]
    return migrants


def receive_migrants(island: Island, migrants: List[Individual], N: int) -> List[Individual]:
    lam = island.penalty_factor
    for mig in migrants:
        mig.fitness = mig.obj_val if mig.is_feasible else (mig.obj_val + lam * mig.cv_val)
    return _select_top_n_with_feasible_elite(island.population + migrants, N)


def multi_island_ga(cfg: Config, assignment: Dict[str, str]) -> Individual:
    random.seed(cfg.RANDOM_SEED)
    np.random.seed(cfg.RANDOM_SEED)

    n_genes, bounds = initialize_bounds(cfg)
    xl = np.array([b[0] for b in bounds], dtype=float)
    xu = np.array([b[1] for b in bounds], dtype=float)
    span = xu - xl

    # Identical initialization & RNG sequence to stage2_mechanism_ablation.py Group D
    init_g = np.random.uniform(xl[None, :], xu[None, :], size=(cfg.K * cfg.N, n_genes))
    islands = []
    for k in range(cfg.K):
        isl = Island.__new__(Island)
        isl.penalty_factor = float(cfg.LAMBDA_0)
        isl.best_history = []
        s, e = k * cfg.N, (k + 1) * cfg.N
        isl.population = [Individual(init_g[idx]) for idx in range(s, e)]
        evaluate_batch_fast(isl.population, assignment, cfg, isl.penalty_factor)
        islands.append(isl)

    random.seed(cfg.RANDOM_SEED + 100)
    np.random.seed(cfg.RANDOM_SEED + 100)

    global_best: Optional[Individual] = None
    for isl in islands:
        feas_inds = [ind for ind in isl.population if ind.is_feasible]
        cand = min(feas_inds, key=lambda x: x.obj_val) if feas_inds else min(isl.population, key=lambda x: x.cv_val)
        if global_best is None or            (cand.is_feasible and not global_best.is_feasible) or            (cand.is_feasible and global_best.is_feasible and cand.obj_val < global_best.obj_val - 1e-12) or            (not cand.is_feasible and not global_best.is_feasible and cand.cv_val < global_best.cv_val - 1e-12):
            global_best = clone_individual(cand)

    print("=" * 72)
    print(f"IM-APGA started (seed={cfg.RANDOM_SEED})")
    print(f"  Islands V={cfg.K}, pop/island W={cfg.N}, migration interval Gm={cfg.Gm}, rate mr={cfg.mr}")
    print(f"  In-station load factor: IN_STATION_LOAD_FACTOR={cfg.IN_STATION_LOAD_FACTOR}")
    print(f"  Effective demand rule: D_actual = D_budget(p) * S_c (coupled relaxation)")
    print(f"  Pricing mode: {'Uniform' if cfg.UNIFORM_PRICING else 'Station-differentiated'}, dimension D={n_genes}")
    print(f"  Community assignment: {assignment}")
    print("=" * 72)

    for generation in range(1, cfg.MAX_ITER + 1):
        for k in range(cfg.K):
            isl = islands[k]
            fit_arr = np.array([ind.fitness for ind in isl.population], dtype=float)
            cand = np.random.randint(0, cfg.N, size=(cfg.N, cfg.TOURNAMENT_SIZE))
            win_col = np.argmin(fit_arr[cand], axis=1)
            winners = cand[np.arange(cfg.N), win_col]
            parents_g = np.array([isl.population[w].genes for w in winners], dtype=float)

            # Vectorized SBX + Polynomial Mutation (identical to stage2_mechanism_ablation.py)
            half = cfg.N // 2
            p1, p2 = parents_g[:half], parents_g[half:2 * half]
            c1, c2 = p1.copy(), p2.copy()
            do_cx = (np.random.rand(half, n_genes) < cfg.PC) & (np.abs(p1 - p2) > 1e-14)
            cx_i, cx_j = np.nonzero(do_cx)
            if cx_i.size > 0:
                v1, v2 = p1[cx_i, cx_j], p2[cx_i, cx_j]
                y1, y2 = np.minimum(v1, v2), np.maximum(v1, v2)
                diff = y2 - y1
                xl_j, xu_j = xl[cx_j], xu[cx_j]
                u = np.random.rand(cx_i.size)
                inv_e = 1.0 / (cfg.SBX_ETA + 1.0)
                beta1 = 1.0 + 2.0 * (y1 - xl_j) / diff
                alpha1 = 2.0 - np.power(beta1, -(cfg.SBX_ETA + 1.0))
                bq1 = np.where(u <= 1.0 / alpha1, np.power(u * alpha1, inv_e),
                               np.power(1.0 / np.maximum(2.0 - u * alpha1, 1e-14), inv_e))
                c1[cx_i, cx_j] = np.clip(0.5 * ((y1 + y2) - bq1 * diff), xl_j, xu_j)
                beta2 = 1.0 + 2.0 * (xu_j - y2) / diff
                alpha2 = 2.0 - np.power(beta2, -(cfg.SBX_ETA + 1.0))
                bq2 = np.where(u <= 1.0 / alpha2, np.power(u * alpha2, inv_e),
                               np.power(1.0 / np.maximum(2.0 - u * alpha2, 1e-14), inv_e))
                c2[cx_i, cx_j] = np.clip(0.5 * ((y1 + y2) + bq2 * diff), xl_j, xu_j)

            off_g = np.vstack([c1, c2])
            if cfg.N % 2 == 1:
                off_g = np.vstack([off_g, parents_g[-1:]])

            do_mut = np.random.rand(cfg.N, n_genes) < cfg.Pm
            m_i, m_j = np.nonzero(do_mut)
            if m_i.size > 0:
                x = off_g[m_i, m_j]
                xl_j, xu_j, sp_j = xl[m_j], xu[m_j], span[m_j]
                d1, d2 = (x - xl_j) / sp_j, (xu_j - x) / sp_j
                um = np.random.rand(m_i.size)
                mpow = 1.0 / (cfg.POLY_ETA + 1.0)
                low_m = um <= 0.5
                dq = np.empty(m_i.size, dtype=float)
                if np.any(low_m):
                    u_l = um[low_m]
                    val1 = 2.0 * u_l + (1.0 - 2.0 * u_l) * np.power(np.maximum(1.0 - d1[low_m], 0.0), cfg.POLY_ETA + 1.0)
                    dq[low_m] = np.power(np.maximum(val1, 0.0), mpow) - 1.0
                high_m = ~low_m
                if np.any(high_m):
                    u_h = um[high_m]
                    val2 = 2.0 * (1.0 - u_h) + (u_h - 0.5) * np.power(np.maximum(1.0 - d2[high_m], 0.0), cfg.POLY_ETA + 1.0)
                    dq[high_m] = 1.0 - np.power(np.maximum(val2, 0.0), mpow)
                off_g[m_i, m_j] = np.clip(x + dq * sp_j, xl_j, xu_j)

            offspring = [Individual(off_g[idx]) for idx in range(cfg.N)]
            evaluate_batch_fast(offspring, assignment, cfg, isl.penalty_factor)
            isl.population = elitism_selection(isl.population, offspring, cfg.N)

        if generation % cfg.Gm == 0:
            migrants = select_migrants(islands, cfg.mr, cfg.N)
            for k in range(cfg.K):
                incoming = migrants[(k - 1) % cfg.K]
                islands[k].population = receive_migrants(islands[k], incoming, cfg.N)

        for k in range(cfg.K):
            if generation % cfg.LAMBDA_ADJUST_PERIOD == 0:
                update_adaptive_penalty(islands[k], generation, cfg)

        improved = False
        for island in islands:
            feas_inds = [ind for ind in island.population if ind.is_feasible]
            island_best = min(feas_inds, key=lambda x: x.obj_val) if feas_inds else min(island.population, key=lambda x: x.cv_val)
            island.best_history.append(island_best.obj_val)
            if (island_best.is_feasible and not global_best.is_feasible) or                (island_best.is_feasible and global_best.is_feasible and island_best.obj_val < global_best.obj_val - 1e-12) or                (not island_best.is_feasible and not global_best.is_feasible and island_best.cv_val < global_best.cv_val - 1e-12):
                improved = True
                global_best = clone_individual(island_best)

        if generation % 50 == 0 or improved:
            g = global_best
            mark = "Feasible" if g.is_feasible else "Infeasible"
            print(f"Gen {generation:4d} | Satisfaction={-g.obj_val:.6f} | CV={g.cv_val:.6f} [{mark}] "
                  f"| Island0 lambda={islands[0].penalty_factor:.4f}")

    print(f"Evolution finished (final_gen={cfg.MAX_ITER})")
    if not global_best.is_feasible:
        print(f"[Warning] No strictly feasible solution found; min CV = {global_best.cv_val:.6e}")
    return global_best


def print_results(best: Individual, assignment: Dict[str, str], cfg: Config):
    actual_demand, station_monthly, comm_S, station_S2, station_U, station_s3 = \
        compute_actual_demand(best.genes, assignment, cfg)
    annual_profit, annual_subsidy, profit_rate, station_svc_actual = \
        calculate_financials(best.genes, assignment, actual_demand, cfg)

    print("\n" + "=" * 72)
    print("IM-APGA Optimal Differentiated Service Pricing & Operational Summary")
    print("=" * 72)

    print("\n1. Optimal Service Prices (CNY/visit)")
    if cfg.UNIFORM_PRICING:
        print(f"{'Service':<30} {'Base':>8} {'Optimal':>10} {'Change':>10} {'DirectCost':>10}")
        for j, svc in enumerate(SERVICE_NAMES[:5]):
            bp = BASE_PRICE[j]
            p = best.genes[j]
            ch = (p - bp) / bp * 100.0 if bp > 0 else 0.0
            print(f"{svc:<10} {bp:>8.2f} {p:>10.2f} {ch:>+9.1f}% {DIRECT_COST[j]:>10.2f}")
    else:
        for i, st in enumerate(STATION_LOCATIONS):
            off = i * 5
            print(f"\nStation {st} ({['', 'Small', 'Medium', 'Large'][STATION_SIZES[i]]}):")
            print(f"  {'Service':<30} {'Base':>6} {'Optimal':>8} {'Change':>10}")
            for j in range(5):
                bp = BASE_PRICE[j]
                p = best.genes[off + j]
                ch = (p - bp) / bp * 100.0 if bp > 0 else 0.0
                print(f"  {SERVICE_NAMES[j]:<10} {bp:>6.2f} {p:>8.2f} {ch:>+9.1f}%")

    print(f"\n2. Annual Station Financial Indicators (10^4 CNY, D_actual = D_budget * S_c)")
    print(f"{'Stn':<6} {'Visits(1e4)':>12} {'Rev(1e4)':>10} {'Direct(1e4)':>12} "
          f"{'Gross':>10} {'Subsidy':>10} {'FixedOp':>12} {'NetProfit':>10} {'Margin':>8}")
    total_trips = total_rev = total_cost = total_profit = total_subsidy = total_op = total_net = 0.0
    for st in STATION_LOCATIONS:
        i = STATION_LOCATIONS.index(st)
        size = STATION_SIZES[i]
        params = STATION_PARAMS[size]
        op = params['annual_depreciation'] + params['daily_fixed'] * 365.0 / 10000.0
        actual_annual = np.sum(station_svc_actual[st]) * 12.0 / 10000.0

        if cfg.UNIFORM_PRICING:
            st_prices = np.concatenate([best.genes, [0.0]])
        else:
            off = i * 5
            st_prices = np.concatenate([best.genes[off:off + 5], [0.0]])

        rev = sum(station_svc_actual[st][j] * st_prices[j] for j in PAID_IDX) * 12.0 / 10000.0
        cost = sum(station_svc_actual[st][j] * DIRECT_COST[j] for j in range(N_SERVICES)) * 12.0 / 10000.0
        profit = rev - cost
        subsidy = annual_subsidy[st] / 10000.0
        net_p = profit + subsidy - op
        print(f"{st:<6} {actual_annual:>14.2f} {rev:>10.2f} {cost:>12.2f} "
              f"{profit:>10.2f} {subsidy:>10.2f} {op:>12.2f} {net_p:>10.2f} {profit_rate[st] * 100.0:>7.2f}%")
        total_trips += actual_annual
        total_rev += rev
        total_cost += cost
        total_profit += profit
        total_subsidy += subsidy
        total_op += op
        total_net += net_p
    print(f"{'Total':<6} {total_trips:>14.2f} {total_rev:>10.2f} {total_cost:>12.2f} {total_profit:>10.2f} {total_subsidy:>10.2f} {total_op:>12.2f} {total_net:>10.2f}")

    print(f"\n3. Community Satisfaction Breakdown")
    print(f"{'Comm':<6} {'Stn':>6} {'Dist(m)':>8} {'S1(Dist)':>9} {'S2(Resp)':>9} {'S3(Price)':>9} {'Overall S':>11} {'Elderly':>8}")
    wsum = tpop = 0.0
    for c in COMMUNITIES:
        st = assignment[c]
        d = DISTANCE_MATRIX[c][st]
        s1 = get_s1(d)
        s2 = station_S2[st]
        s3 = station_s3[st]
        S = comm_S[c]
        pop = ELDERLY_DATA[c]['total']
        wsum += pop * S
        tpop += pop
        print(f"{c:<6} {st:>6} {d:>8} {s1:>9.2f} {s2:>9.2f} {s3:>9.4f} {S:>11.4f} {pop:>8}")
    print(f"\nRegional elderly-population-weighted mean satisfaction: {wsum / tpop:.6f}")
    print(f"Constraint violation CV: {best.cv_val:.6e} (feasible: {best.is_feasible})")

    print(f"\n4. Monthly In-Station Workload, Utilization, and S2 (IN_STATION_LOAD_FACTOR = {cfg.IN_STATION_LOAD_FACTOR})")
    for st in STATION_LOCATIONS:
        i = STATION_LOCATIONS.index(st)
        cap = STATION_PARAMS[STATION_SIZES[i]]['monthly_cap']
        print(f"  Station {st}: in-station visits={station_monthly[st]:.0f}/mo, capacity={cap}/mo, "
              f"utilization U={station_U[st]:.4f} ({station_U[st]*100:.2f}%), S2={station_S2[st]:.2f}")

    print(f"\n5. Demand Conversion Analysis (Theoretical -> Budget-Adjusted -> Effective Visits)")
    base_genes = BASE_PRICE[:5] if cfg.UNIFORM_PRICING else np.tile(BASE_PRICE[:5], N_STATIONS)
    base_budget_dem = compute_budget_demand(base_genes, assignment, cfg)
    opt_budget_dem = compute_budget_demand(best.genes, assignment, cfg)
    base_actual_dem, _, _, _, _, _ = compute_actual_demand(base_genes, assignment, cfg)
    print(f"{'Comm':<4} {'Theory/mo':>10} {'BaseBudget':>12} {'OptBudget':>12} {'BudgetChg':>10} {'BaseEff':>12} {'OptEff':>12}")
    for c in COMMUNITIES:
        theory_total = sum(np.sum(DEMAND_PER_CAPITA[etype]) * ELDERLY_DATA[c][etype]
                           for etype in ['Independent', 'Semi-disabled', 'Disabled'])
        b_bud = np.sum(base_budget_dem[c])
        o_bud = np.sum(opt_budget_dem[c])
        ch_bud = (o_bud - b_bud) / b_bud * 100.0 if b_bud > 0 else 0.0
        b_act = np.sum(base_actual_dem[c])
        o_act = np.sum(actual_demand[c])
        print(f"{c:<4} {theory_total:>10.0f} {b_bud:>12.0f} {o_bud:>12.0f} {ch_bud:>+9.2f}% {b_act:>12.0f} {o_act:>12.0f}")

    result = {
        'pricing_mode': 'uniform' if cfg.UNIFORM_PRICING else 'autonomous',
        'random_seed': cfg.RANDOM_SEED,
        'in_station_load_factor': cfg.IN_STATION_LOAD_FACTOR,
        'genes': [round(float(x), 4) for x in best.genes],
        'satisfaction': {k: round(float(v), 4) for k, v in comm_S.items()},
        'weighted_avg_satisfaction': round(float(wsum / tpop), 6),
        'profit_rates': {k: round(float(v), 6) for k, v in profit_rate.items()},
        'utilization': {k: round(float(v), 4) for k, v in station_U.items()},
        'fitness': float(best.fitness),
        'objective': float(best.obj_val),
        'cv': float(best.cv_val),
        'feasible': bool(best.is_feasible),
    }
    with open('stage2_im_apga_result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def main():
    cfg = Config()
    assignment = determine_coverage(cfg)
    best = multi_island_ga(cfg, assignment)
    print_results(best, assignment, cfg)


if __name__ == '__main__':
    main()