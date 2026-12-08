# -*- coding: utf-8 -*-
import random
import numpy as np


NUM_CANDIDATES = 10
MAX_BUDGET = 120.0
SERVICE_RADIUS = 1000.0


SCALE_CONFIG = {
    0: (0.0, 0),
    1: (18.0, 1000),
    2: (32.0, 2000),
    3: (45.0, 3000)
}
DAILY_FIXED_COST = {1: 2000.0, 2: 3200.0, 3: 4400.0}
DEPRECIATION_YEARS = 20
SUBSIDY_DAILY_CAP = {1: 1000.0, 2: 1800.0, 3: 2600.0}
SUBSIDY_PER_TRIP = 2.0


IN_STATION_LOAD_FACTOR = 0.87

SAFE_CAPACITY_RATIO = 0.945


RELAX_MAX_ITER = 60
RELAX_TOL = 1e-9
RELAX_COLLECT_DIAG = False
_RELAX_DIAG = {}


W1_COV = 0.5
W2_SAT = 0.5


POP_SIZE = 100
MAX_ITER = 300
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
RANDOM_SEED = 42


COMMUNITIES = list("ABCDEFGHIJ")


DEFAULT_DIST_MAT = np.array([
    [   0,  600, 1200,  900, 1500, 1800, 1300,  700, 1100,  500],
    [ 600,    0,  800,  500, 1100, 1400,  900,  400,  700,  300],
    [1200,  800,    0,  700,  600,  900,  500,  900,  600,  700],
    [ 900,  500,  700,    0,  800, 1100,  600,  300,  500,  400],
    [1500, 1100,  600,  800,    0,  500,  400, 1000,  500,  800],
    [1800, 1400,  900, 1100,  500,    0,  500, 1200,  700, 1100],
    [1300,  900,  500,  600,  400,  500,    0,  800,  400,  600],
    [ 700,  400,  900,  300, 1000, 1200,  800,    0,  600,  300],
    [1100,  700,  600,  500,  500,  700,  400,  600,    0,  400],
    [ 500,  300,  700,  400,  800, 1100,  600,  300,  400,    0]
], dtype=float)


DEFAULT_POP_DATA = [788.0, 673.0, 1018.0, 603.0, 869.0, 522.0, 957.0, 629.0, 815.0, 726.0]


DEFAULT_MONTHLY_DEMAND = [26038.0, 21697.0, 34697.0, 18791.0, 29104.0, 15614.0, 32240.0, 19784.0, 26897.0, 23506.0]

DEFAULT_DAILY_DEMAND = [(m / 30.0) * IN_STATION_LOAD_FACTOR for m in DEFAULT_MONTHLY_DEMAND]


DEFAULT_SERVICE_BREAKDOWN = {
    'A': np.array([12460, 8031, 2061, 2228, 687, 571], dtype=float),
    'B': np.array([10364, 6681, 1714, 1854, 571, 513], dtype=float),
    'C': np.array([16453, 10677, 2881, 2980, 960, 746], dtype=float),
    'D': np.array([9037,  5795, 1426, 1601, 476, 456], dtype=float),
    'E': np.array([13846, 8960, 2370, 2494, 790, 644], dtype=float),
    'F': np.array([7609,  4834, 1101, 1326, 367, 377], dtype=float),
    'G': np.array([15319, 9923, 2644, 2765, 881, 708], dtype=float),
    'H': np.array([9547,  6111, 1487, 1686, 495, 458], dtype=float),
    'I': np.array([12854, 8290, 2140, 2300, 713, 600], dtype=float),
    'J': np.array([11297, 7257, 1815, 2007, 605, 525], dtype=float),
}
BASE_PRICE = np.array([10.0, 20.0, 30.0, 28.0, 25.0, 0.0])
DIRECT_COST = np.array([8.0, 16.0, 24.0, 23.0, 20.0, 8.0])


_RAW_METRICS_CACHE = {}


def set_random_seed(seed: int):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)


def clear_cache():

    _RAW_METRICS_CACHE.clear()
    _RELAX_DIAG.clear()


def _param_fingerprint(pop_data, demand_data) -> tuple:


    return (
        SAFE_CAPACITY_RATIO,
        SERVICE_RADIUS,
        IN_STATION_LOAD_FACTOR,
        len(demand_data),
        sum(demand_data),
        demand_data[0],
        demand_data[-1],
        sum(pop_data),
        pop_data[0],
        pop_data[-1],
    )


def _loads_close(a: dict, b: dict, tol: float) -> bool:

    for j, va in a.items():
        vb = b.get(j, 0.0)
        if abs(va - vb) > tol * max(1.0, abs(va), abs(vb)):
            return False
    return True


def _capacity_penalty(station_loads: dict, comm_sats: dict, alloc: dict,
                      satisfaction: float, S_vec: np.ndarray, active) -> tuple:


    for j in active:
        cap_safe = SCALE_CONFIG[S_vec[j]][1] * SAFE_CAPACITY_RATIO
        if station_loads[j] > cap_safe:
            ratio = station_loads[j] / cap_safe
            satisfaction /= (ratio ** 2)
            for i, aj in alloc.items():
                if aj == j and i in comm_sats:
                    comm_sats[i] = comm_sats[i] / ratio
            if ratio > 1.5:
                for i, aj in alloc.items():
                    if aj == j and i in comm_sats:
                        comm_sats[i] = min(comm_sats[i], 0.1)

                satisfaction = min(0.1, max(comm_sats.values()))
    return satisfaction, comm_sats


def verify_data_consistency(raise_on_error: bool = False) -> bool:

    ok = True
    for i, c in enumerate(COMMUNITIES):
        derived = float(np.sum(DEFAULT_SERVICE_BREAKDOWN[c]))
        if abs(derived - float(DEFAULT_MONTHLY_DEMAND[i])) > 0.5:
            ok = False
            msg = f"Community {c}: sum of breakdown {derived:.4f} != DEFAULT_MONTHLY_DEMAND[{i}]={DEFAULT_MONTHLY_DEMAND[i]:.4f}"
            if raise_on_error:
                raise ValueError(msg)
            print("[Warning]", msg)
    return ok


def rebuild_demand_from_breakdown():

    global DEFAULT_MONTHLY_DEMAND, DEFAULT_DAILY_DEMAND
    DEFAULT_MONTHLY_DEMAND = [float(np.sum(DEFAULT_SERVICE_BREAKDOWN[c])) for c in COMMUNITIES]
    DEFAULT_DAILY_DEMAND = [(m / 30.0) * IN_STATION_LOAD_FACTOR for m in DEFAULT_MONTHLY_DEMAND]
    clear_cache()
    return DEFAULT_MONTHLY_DEMAND, DEFAULT_DAILY_DEMAND


class Chromosome:

    def __init__(self, n: int):
        self.S = np.zeros(n, dtype=int)
        self.f1 = float('inf')
        self.f2 = float('inf')
        self.cost = 0.0
        self.coverage = 0.0
        self.satisfaction = 0.0
        self.station_loads = {}
        self.community_satisfactions = {}
        self.community_actual_demands = {}
        self.rank = -1
        self.crowding_distance = 0.0
        self.domination_count = 0
        self.dominated_solutions = None


def clone_chromosome(ind: Chromosome) -> Chromosome:

    new_ind = Chromosome(len(ind.S))
    new_ind.S = ind.S.copy()
    new_ind.f1 = ind.f1
    new_ind.f2 = ind.f2
    new_ind.cost = ind.cost
    new_ind.coverage = ind.coverage
    new_ind.satisfaction = ind.satisfaction
    new_ind.station_loads = ind.station_loads.copy() if ind.station_loads else {}
    new_ind.community_satisfactions = ind.community_satisfactions.copy() if ind.community_satisfactions else {}
    new_ind.community_actual_demands = ind.community_actual_demands.copy() if ind.community_actual_demands else {}
    new_ind.rank = ind.rank
    new_ind.crowding_distance = ind.crowding_distance
    return new_ind


def compute_raw_metrics(S_vec: np.ndarray, dist_mat: np.ndarray, pop_data: list, demand_data: list):


    use_cache = (dist_mat is DEFAULT_DIST_MAT and pop_data is DEFAULT_POP_DATA and demand_data is DEFAULT_DAILY_DEMAND)
    if use_cache:
        key = (tuple(int(x) for x in S_vec), _param_fingerprint(pop_data, demand_data))
        if key in _RAW_METRICS_CACHE:
            cov, sat, loads, sats, dems = _RAW_METRICS_CACHE[key]
            return cov, sat, loads.copy(), sats.copy(), dems.copy()

    active = np.where(S_vec > 0)[0]
    if len(active) == 0:
        return 0.0, 0.0, {}, {}, {}


    total_pop = sum(pop_data)
    covered_pop = 0.0
    alloc = {}
    for i in range(NUM_CANDIDATES):
        reach = [j for j in active if dist_mat[i][j] <= SERVICE_RADIUS]
        if reach:
            best_j = min(reach, key=lambda j: (dist_mat[i][j], -S_vec[j]))
            alloc[i] = best_j
            covered_pop += pop_data[i]
    coverage = covered_pop / total_pop if total_pop > 0 else 0.0


    prev_loads = {j: 0.0 for j in active}
    station_loads = {j: 0.0 for j in active}
    current_demands = {}
    hist_loads, hist_demands = [], []
    relaxation_status = "max_iter"

    def _branch_satisfaction(loads, demands) -> float:

        td = sum(ad for ad, _ in demands.values())
        if td <= 0:
            return 0.0
        s0 = sum(ad * s for ad, s in demands.values()) / td
        sats0 = {i: s for i, (ad, s) in demands.items()}
        s0, _ = _capacity_penalty(dict(loads), sats0, alloc, s0, S_vec, active)
        return s0

    for _step in range(RELAX_MAX_ITER):
        station_loads = {j: 0.0 for j in active}
        current_demands = {}
        for i, j in alloc.items():
            d = dist_mat[i][j]
            s1 = 1.0 if d <= 300 else 0.9 if d <= 500 else 0.75 if d <= 650 else 0.6
            u = prev_loads[j] / SCALE_CONFIG[S_vec[j]][1]
            s2 = 1.0 if u <= 0.6 else 0.93 if u <= 0.75 else 0.85 if u <= 0.85 else 0.72 if u <= 0.95 else 0.6
            s3 = 1.0
            s = max(0.6, min(1.0, 0.2 * s1 + 0.3 * s2 + 0.5 * s3))
            ad = demand_data[i] * s
            current_demands[i] = (ad, s)
            station_loads[j] += ad


        if _step > 0 and _loads_close(station_loads, prev_loads, RELAX_TOL):
            relaxation_status = "converged@%d" % (_step + 1)
            break

        if len(hist_loads) >= 2 and _loads_close(station_loads, hist_loads[-2], RELAX_TOL):
            alt = [(hist_loads[-2], hist_demands[-2]), (hist_loads[-1], hist_demands[-1])]
            pick = min(alt, key=lambda c: _branch_satisfaction(c[0], c[1]))
            station_loads, current_demands = pick[0].copy(), pick[1].copy()
            relaxation_status = "oscillation@%d" % (_step + 1)
            break

        hist_loads.append(station_loads.copy())
        hist_demands.append(current_demands.copy())
        prev_loads = station_loads.copy()

    if RELAX_COLLECT_DIAG:
        _RELAX_DIAG[tuple(int(x) for x in S_vec)] = relaxation_status

    comm_sats = {}
    comm_demands = {}
    td = ts = 0.0
    for i, (ad, s) in current_demands.items():
        td += ad
        ts += ad * s
        comm_sats[i] = s
        comm_demands[i] = ad
    satisfaction = ts / td if td > 0 else 0.0


    satisfaction, comm_sats = _capacity_penalty(station_loads, comm_sats, alloc, satisfaction, S_vec, active)

    if use_cache:
        _RAW_METRICS_CACHE[key] = (coverage, satisfaction, station_loads.copy(), comm_sats.copy(), comm_demands.copy())
    return coverage, satisfaction, station_loads, comm_sats, comm_demands


def evaluate_objectives(ind: Chromosome, dist_mat: np.ndarray, pop_data: list, demand_data: list):

    ind.cost = sum(SCALE_CONFIG[s][0] for s in ind.S)
    if ind.cost > MAX_BUDGET or ind.cost <= 0:
        ind.f1 = ind.f2 = float('inf')
        ind.coverage = ind.satisfaction = 0.0
        ind.station_loads = {}
        ind.community_satisfactions = {}
        ind.community_actual_demands = {}
        return

    cov, sat, loads, sats, dems = compute_raw_metrics(ind.S, dist_mat, pop_data, demand_data)
    if cov == 0.0 and sat == 0.0:
        ind.f1 = ind.f2 = float('inf')
        ind.coverage = ind.satisfaction = 0.0
        ind.station_loads = {}
        ind.community_satisfactions = {}
        ind.community_actual_demands = {}
        return

    ind.coverage = cov
    ind.satisfaction = sat
    ind.station_loads = loads
    ind.community_satisfactions = sats
    ind.community_actual_demands = dems
    ind.f1 = -ind.coverage
    ind.f2 = -ind.satisfaction


def initialize_population(pop_size: int, n: int) -> list:

    population = []
    for _ in range(pop_size):
        ind = Chromosome(n)
        indices = list(range(n))
        random.shuffle(indices)
        cur_cost = 0.0
        for idx in indices:
            scale = random.choice([0, 1, 2, 3])
            c = SCALE_CONFIG[scale][0]
            if cur_cost + c <= MAX_BUDGET:
                ind.S[idx] = scale
                cur_cost += c
            else:
                for smaller in [2, 1]:
                    if scale > smaller and cur_cost + SCALE_CONFIG[smaller][0] <= MAX_BUDGET:
                        ind.S[idx] = smaller
                        cur_cost += SCALE_CONFIG[smaller][0]
                        break
        if np.sum(ind.S) == 0:
            ind.S[random.randint(0, n - 1)] = 1
        population.append(ind)
    return population


def apply_budget_correction(ind: Chromosome, dist_mat: np.ndarray, pop_data: list,
                            demand_data: list, mode: str = "adaptive") -> Chromosome:


    while True:
        cost = sum(SCALE_CONFIG[s][0] for s in ind.S)
        if cost <= MAX_BUDGET:
            break

        active = [i for i, s in enumerate(ind.S) if s > 0]
        if not active:
            break
        if len(active) == 1 and ind.S[active[0]] == 1:
            break

        if mode == "random":
            candidates = [k for k in active if not (len(active) == 1 and ind.S[k] == 1)]
            ind.S[random.choice(candidates)] -= 1
            continue
        elif mode == "fixed":
            candidates = [k for k in active if not (len(active) == 1 and ind.S[k] == 1)]
            ind.S[candidates[0]] -= 1
            continue

        base_f1, base_f2, _, _, _ = compute_raw_metrics(ind.S, dist_mat, pop_data, demand_data)
        best_candidates = []
        min_eta = float('inf')
        max_dc = -1.0

        for k in active:
            if len(active) == 1 and ind.S[k] == 1:
                continue

            s_cur = ind.S[k]
            s_new = s_cur - 1
            delta_c = SCALE_CONFIG[s_cur][0] - SCALE_CONFIG[s_new][0]

            temp_S = ind.S.copy()
            temp_S[k] = s_new
            new_f1, new_f2, _, _, _ = compute_raw_metrics(temp_S, dist_mat, pop_data, demand_data)

            delta_f1 = max(0.0, base_f1 - new_f1)
            delta_f2 = max(0.0, base_f2 - new_f2)

            L_k = W1_COV * delta_f1 + W2_SAT * delta_f2
            eta_k = L_k / delta_c if delta_c > 0 else float('inf')

            if eta_k < min_eta - 1e-9:
                min_eta = eta_k
                max_dc = delta_c
                best_candidates = [k]
            elif abs(eta_k - min_eta) <= 1e-9:
                if delta_c > max_dc + 1e-9:
                    max_dc = delta_c
                    best_candidates = [k]
                elif abs(delta_c - max_dc) <= 1e-9:
                    best_candidates.append(k)

        if not best_candidates:
            break
        chosen_k = random.choice(best_candidates)
        ind.S[chosen_k] -= 1

    return ind


def crossover_with_correction(p1: Chromosome, p2: Chromosome, n: int,
                              dist_mat: np.ndarray, pop_data: list, demand_data: list,
                              repair_mode: str = "adaptive"):
    o1, o2 = clone_chromosome(p1), clone_chromosome(p2)
    sp = random.randint(1, n - 2)
    o1.S[sp:], o2.S[sp:] = o2.S[sp:].copy(), o1.S[sp:].copy()
    o1 = apply_budget_correction(o1, dist_mat, pop_data, demand_data, mode=repair_mode)
    o2 = apply_budget_correction(o2, dist_mat, pop_data, demand_data, mode=repair_mode)
    return o1, o2


def mutation_with_correction(ind: Chromosome, n: int,
                             dist_mat: np.ndarray, pop_data: list, demand_data: list,
                             repair_mode: str = "adaptive"):
    idx = random.randint(0, n - 1)
    ind.S[idx] = random.choice([0, 1, 2, 3])
    return apply_budget_correction(ind, dist_mat, pop_data, demand_data, mode=repair_mode)


def _dedup_by_genotype(pool: list, target_size: int) -> list:


    best = {}
    order = []
    for ind in pool:
        key = tuple(int(v) for v in ind.S)
        if key not in best:
            best[key] = ind
            order.append(key)
        elif (ind.f1, ind.f2) < (best[key].f1, best[key].f2):
            best[key] = ind
    uniq = [best[k] for k in order]
    if len(uniq) >= target_size:
        return uniq

    chosen = {id(x) for x in uniq}
    for ind in pool:
        if len(uniq) >= target_size:
            break
        if id(ind) not in chosen:
            uniq.append(ind)
            chosen.add(id(ind))
    return uniq


def fast_non_dominated_sort(pop: list) -> list:
    fronts = [[]]
    for p in pop:
        p.domination_count = 0
        p.dominated_solutions = []
        for q in pop:
            if (p.f1 <= q.f1 and p.f2 <= q.f2) and (p.f1 < q.f1 or p.f2 < q.f2):
                p.dominated_solutions.append(q)
            elif (q.f1 <= p.f1 and q.f2 <= p.f2) and (q.f1 < p.f1 or q.f2 < p.f2):
                p.domination_count += 1
        if p.domination_count == 0:
            p.rank = 0
            fronts[0].append(p)
    i = 0
    while len(fronts[i]) > 0:
        nxt = []
        for p in fronts[i]:
            for q in p.dominated_solutions:
                q.domination_count -= 1
                if q.domination_count == 0:
                    q.rank = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    for p in pop:
        p.dominated_solutions = None
    return fronts[:-1]


def calculate_crowding_distance(front: list):
    if not front:
        return
    for x in front:
        x.crowding_distance = 0.0
    for obj in ['f1', 'f2']:
        front.sort(key=lambda x: getattr(x, obj))
        front[0].crowding_distance = front[-1].crowding_distance = float('inf')
        fmin = getattr(front[0], obj)
        fmax = getattr(front[-1], obj)
        if fmax - fmin == 0:
            continue
        for i in range(1, len(front) - 1):
            front[i].crowding_distance += (getattr(front[i + 1], obj) - getattr(front[i - 1], obj)) / (fmax - fmin)


def tournament_selection(pop: list, k: int = 2) -> Chromosome:
    best = None
    for _ in range(k):
        ind = random.choice(pop)
        if best is None or ind.rank < best.rank or (ind.rank == best.rank and ind.crowding_distance > best.crowding_distance):
            best = ind
    return clone_chromosome(best)


def run_optimization(dist_mat: np.ndarray, pop_data: list, demand_data: list,
                     repair_mode: str = "adaptive", verbose: bool = True):

    min_feasible_budget = min(SCALE_CONFIG[s][0] for s in (1, 2, 3))
    if MAX_BUDGET < min_feasible_budget:
        raise ValueError(
            f"MAX_BUDGET = {MAX_BUDGET} (1e4 CNY) is below minimum feasible station cost {min_feasible_budget} (1e4 CNY), "
            f"making all individuals infeasible. Increase MAX_BUDGET or lower scale costs."
        )

    population = initialize_population(POP_SIZE, NUM_CANDIDATES)
    for ind in population:
        evaluate_objectives(ind, dist_mat, pop_data, demand_data)
    fronts = fast_non_dominated_sort(population)
    for f in fronts:
        calculate_crowding_distance(f)

    for _ in range(MAX_ITER):
        offspring = []
        while len(offspring) < POP_SIZE:
            p1 = tournament_selection(population)
            p2 = tournament_selection(population)
            if random.random() < CROSSOVER_RATE:
                c1, c2 = crossover_with_correction(p1, p2, NUM_CANDIDATES, dist_mat, pop_data, demand_data, repair_mode)
            else:
                c1, c2 = clone_chromosome(p1), clone_chromosome(p2)
            if random.random() < MUTATION_RATE:
                c1 = mutation_with_correction(c1, NUM_CANDIDATES, dist_mat, pop_data, demand_data, repair_mode)
            if random.random() < MUTATION_RATE:
                c2 = mutation_with_correction(c2, NUM_CANDIDATES, dist_mat, pop_data, demand_data, repair_mode)
            evaluate_objectives(c1, dist_mat, pop_data, demand_data)
            evaluate_objectives(c2, dist_mat, pop_data, demand_data)
            offspring.extend([c1, c2])


        combined = _dedup_by_genotype(population + offspring, POP_SIZE)
        fronts = fast_non_dominated_sort(combined)
        nxt = []
        idx = 0
        while idx < len(fronts) and len(nxt) + len(fronts[idx]) <= POP_SIZE:
            calculate_crowding_distance(fronts[idx])
            nxt.extend(fronts[idx])
            idx += 1
        if len(nxt) < POP_SIZE and idx < len(fronts):
            calculate_crowding_distance(fronts[idx])
            fronts[idx].sort(key=lambda x: x.crowding_distance, reverse=True)
            nxt.extend(fronts[idx][:POP_SIZE - len(nxt)])
        population = nxt

    pareto = fast_non_dominated_sort(population)[0]
    global LAST_POPULATION
    LAST_POPULATION = population
    if not verbose:
        return pareto

    print("=" * 72)
    print(f"ABD-NSGA-II optimization completed | Seed: {RANDOM_SEED} | Repair mode: {repair_mode}")
    print(f"In-station load factor: IN_STATION_LOAD_FACTOR = {IN_STATION_LOAD_FACTOR}")
    print("=" * 72)
    if RELAX_COLLECT_DIAG and _RELAX_DIAG:
        n_conv = sum(1 for v in _RELAX_DIAG.values() if v.startswith("converged"))
        n_osc = sum(1 for v in _RELAX_DIAG.values() if v.startswith("oscillation"))
        n_max = sum(1 for v in _RELAX_DIAG.values() if v.startswith("max_iter"))
        print(f"Satisfaction-load coupling diagnostics: converged={n_conv} | 2-cycle={n_osc} | max-iter={n_max}")
        print("=" * 72)

    sn = {1: "Small", 2: "Medium", 3: "Large"}
    seen = set()

    for sol in sorted(pareto, key=lambda x: (x.f1, x.f2)):
        key = tuple(sol.S)
        if key in seen:
            continue
        seen.add(key)

        built = [f"{COMMUNITIES[i]}({sn[sol.S[i]]})" for i in range(NUM_CANDIDATES) if sol.S[i] > 0]
        print(f"\n>>> Pareto candidate solution: {', '.join(built)}")
        print(f"Total construction cost: {sol.cost:.2f} x10^4 CNY | Coverage (F1): {sol.coverage:.2%} | Composite service level (F2): {sol.satisfaction:.4f}")

        pop_weighted_sat = sum(pop_data[i] * sol.community_satisfactions.get(i, 0.0) for i in range(NUM_CANDIDATES)) / sum(pop_data)
        print(f"Regional elderly-population-weighted mean satisfaction: {pop_weighted_sat:.4f}")

        print("\n[1] Community composite satisfaction (S = 0.2*S1 + 0.3*S2 + 0.5*S3):")
        for i, nm in enumerate(COMMUNITIES):
            sat = sol.community_satisfactions.get(i, 0.0)
            print(f"  Community {nm}: {sat:.2%}")

        active = np.where(sol.S > 0)[0]
        print("\n[2] Monthly in-station workload and capacity utilization (D_actual = D_budget * S_i):")
        for j in active:
            scale = sol.S[j]
            mmax = SCALE_CONFIG[scale][1] * 30
            mload = int(round(sol.station_loads.get(j, 0.0) * 30))
            util = mload / mmax if mmax > 0 else 0.0
            s2_val = 1.0 if util <= 0.6 else 0.93 if util <= 0.75 else 0.85 if util <= 0.85 else 0.72 if util <= 0.95 else 0.6
            st = "Overloaded" if util > 1.0 else "Full" if util > 0.95 else "Healthy"
            print(f"  Station {COMMUNITIES[j]} ({sn[scale]}): {mload}/{mmax} visits/mo | Utilization={util:.2%} [{st}, S2={s2_val:.2f}]")

        print("\n[3] Spatial coverage and workload distribution:")
        scov = {j: {"pop": 0.0, "dem": 0.0, "c": []} for j in active}
        for i in range(NUM_CANDIDATES):
            reach = [j for j in active if dist_mat[i][j] <= SERVICE_RADIUS]
            if reach:
                bj = min(reach, key=lambda j: (dist_mat[i][j], -sol.S[j]))
                scov[bj]["pop"] += pop_data[i]
                scov[bj]["dem"] += sol.community_actual_demands.get(i, 0.0)
                scov[bj]["c"].append(COMMUNITIES[i])
        tp = sum(pop_data)
        tdem = sum(sol.community_actual_demands.values())
        for j in active:
            cv = scov[j]
            print(f"  Station {COMMUNITIES[j]} ({sn[sol.S[j]]}): communities=[{','.join(cv['c'])}] | "
                  f"elderly pop={cv['pop']:.0f} ({cv['pop']/tp*100:.1f}%) | "
                  f"daily in-station demand={cv['dem']:.1f} visits ({cv['dem']/tdem*100:.1f}%)")

        print("\n[4] Annual station financial summary at benchmark prices (D_actual = D_budget * S_i):")
        for j in active:
            scale = sol.S[j]
            dep = SCALE_CONFIG[scale][0] / DEPRECIATION_YEARS
            mgmt = DAILY_FIXED_COST.get(scale, 0.0) * 365.0 / 10000.0
            op = dep + mgmt

            rev_yr = cost_yr = sub_raw_yr = 0.0
            for c_name in scov[j]["c"]:
                c_idx = COMMUNITIES.index(c_name)
                sat_factor = sol.community_satisfactions.get(c_idx, 1.0)
                svc_vec = DEFAULT_SERVICE_BREAKDOWN[c_name] * sat_factor
                rev_yr += np.sum(svc_vec[:5] * BASE_PRICE[:5]) * 12.0 / 10000.0
                cost_yr += np.sum(svc_vec * DIRECT_COST) * 12.0 / 10000.0
                sub_raw_yr += np.sum(svc_vec[:5] * SUBSIDY_PER_TRIP) * 12.0 / 10000.0

            gross_profit = rev_yr - cost_yr
            sub_cap_yr = SUBSIDY_DAILY_CAP[scale] * 365.0 / 10000.0
            subsidy = min(sub_raw_yr, sub_cap_yr)
            net_profit = gross_profit + subsidy - op
            profit_rate = net_profit / op * 100.0 if op > 0 else 0.0
            print(f"  Station {COMMUNITIES[j]} ({sn[scale]}): revenue={rev_yr:.2f} | direct_cost={cost_yr:.2f} | "
                  f"gross_profit={gross_profit:.2f} | subsidy={subsidy:.2f} | fixed_op={op:.2f} | "
                  f"net_profit={net_profit:.2f} x10^4 CNY (margin {profit_rate:.2f}%)")

    return pareto


if __name__ == "__main__":
    verify_data_consistency(raise_on_error=False)
    set_random_seed(RANDOM_SEED)
    run_optimization(DEFAULT_DIST_MAT, DEFAULT_POP_DATA, DEFAULT_DAILY_DEMAND, repair_mode="adaptive", verbose=True)
