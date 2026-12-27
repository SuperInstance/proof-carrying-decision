#!/usr/bin/env python3
"""Constraint-native decision advisor: simulation.

Advisor-only framing: every policy below *recommends* an allocation / a
choice. Nothing here gates, blocks, or executes. A human / downstream
system (e.g. Jacquard's decision queue) disposes.

Experiment A: sequential allocation under drifting values.
  Feasible set by construction (floors, caps, reserve, budget) vs
  unconstrained and penalty-tuned baselines, equal budget offered.
Experiment B: snap timing. Deadband deferral vs immediate / fixed delay.
Experiment C: deadband reallocation under switching cost.

Deterministic seeds. Prints JSON + markdown tables.
"""
import json, math, time
import numpy as np

rng_global = np.random.default_rng(20261227)

# ---------------------------------------------------------------- A
N = 8
B = 100.0
FLOORS = np.array([8., 6., 5., 4., 3., 2., 2., 0.])
CAPS = np.array([35., 30., 28., 25., 22., 20., 18., 15.])
RESERVE = 10.0
SPEND = B - RESERVE            # 90; floors sum 30, caps sum 193
SIG_OBS = 0.35                 # log-space observation noise
SIG_DRIFT = 0.08

def util(x, v):
    return float(np.sum(v * np.sqrt(np.maximum(x, 0.0))))

def feasible_opt(v, spend=SPEND):
    """max sum v_i sqrt(x_i) s.t. floors<=x<=caps, sum x = spend.
    KKT: x_i = clamp((v_i/2lam)^2, f_i, c_i); bisect lam. Feasible by
    construction: every iterate of the parameterization is in the set."""
    lo, hi = 1e-9, 1e6
    for _ in range(200):
        lam = math.sqrt(lo * hi)
        x = np.clip((v / (2 * lam)) ** 2, FLOORS, CAPS)
        if x.sum() > spend:
            lo = lam
        else:
            hi = lam
    x = np.clip((v / (2 * math.sqrt(lo * hi))) ** 2, FLOORS, CAPS)
    # exact budget fix-up inside bounds (fp dust only, <<1e-6)
    resid = spend - x.sum()
    for i in np.argsort(-v):
        room = (CAPS[i] - x[i]) if resid > 0 else (x[i] - FLOORS[i])
        d = math.copysign(min(abs(resid), room), resid)
        x[i] += d; resid -= d
        if abs(resid) < 1e-12:
            break
    return x

def proportional_feasible(w, spend=SPEND):
    """Capped proportional (water-filling) allocation of free budget.
    The crate's generic `allocate(weights)` path: feasible for ANY
    non-negative weights, no optimizer assumed."""
    x = FLOORS.copy()
    free = spend - FLOORS.sum()
    active = w > 0
    while free > 1e-12 and active.any():
        share = np.zeros(N)
        share[active] = free * w[active] / w[active].sum()
        room = CAPS - x
        capped = active & (share >= room)
        if not capped.any():
            x += share; free = 0.0
        else:
            add = np.minimum(share, room)
            x += add; free -= add.sum()
            active = active & (x < CAPS - 1e-12)
    return x

def unconstrained(vhat, spend):
    x = vhat ** 2
    return spend * x / x.sum()

def penalty_alloc(vhat, lam_pen, spend=SPEND, steps=300):
    """Gradient ascent on sum=spend, x>=0 simplex-ish (renormalize),
    objective U(x,vhat) - lam * (floor/cap violation)^2. The classic
    soft-constraint route: feasibility is bought with tuning."""
    x = np.full(N, spend / N)
    lr = 2.0
    for _ in range(steps):
        g = vhat / (2 * np.sqrt(np.maximum(x, 1e-9)))
        g = g - 2 * lam_pen * (np.maximum(FLOORS - x, 0) * -1
                               + np.maximum(x - CAPS, 0))
        x = np.maximum(x + lr * g, 0.0)
        x *= spend / x.sum()
        lr *= 0.995
    return x

def violation(x):
    """(any_breach, magnitude) vs floors/caps/reserve/budget law."""
    mag = (np.maximum(FLOORS - x, 0).sum() + np.maximum(x - CAPS, 0).sum()
           + max(0.0, x.sum() - SPEND))   # spending the reserve breaches
    return mag > 1e-9, float(mag)

def exp_a(rounds=4000, seed=1, sig_obs=SIG_OBS, with_penalty=True):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 0.5, N); logv = mu.copy(); v = np.exp(logv)
    policies = ["constrained_opt", "constrained_prop", "unconstr_spend90",
                "unconstr_spend100", "penalty_0.01", "penalty_0.1",
                "penalty_1.0"]
    agg = {p: dict(pay=0.0, regret=0.0, viol_rounds=0, viol_mag=0.0)
           for p in policies}
    oracle_pay = unconstr_oracle_pay = 0.0
    cover = width_rel = 0.0
    certs = []
    for t in range(rounds):
        logv += -0.05 * (logv - mu) + rng.normal(0, SIG_DRIFT, N)
        if rng.random() < 0.02:  # regime shock
            logv[rng.integers(N)] += rng.normal(0, 0.7)
        v = np.exp(logv)
        vhat = v * np.exp(rng.normal(0, sig_obs, N))
        x_or = feasible_opt(v)
        oracle_pay += util(x_or, v)
        unconstr_oracle_pay += util(unconstrained(v, B), v)
        allocs = {
            "constrained_opt": feasible_opt(vhat),
            "constrained_prop": proportional_feasible(vhat ** 2),
            "unconstr_spend90": unconstrained(vhat, SPEND),
            "unconstr_spend100": unconstrained(vhat, B),
            **({"penalty_0.01": penalty_alloc(vhat, 0.01),
            "penalty_0.1": penalty_alloc(vhat, 0.1),
            "penalty_1.0": penalty_alloc(vhat, 1.0)} if with_penalty else {}),
        }
        for p, x in allocs.items():
            pay = util(x, v)
            a = agg[p]
            a["pay"] += pay
            a["regret"] += util(x_or, v) - pay
            bad, mag = violation(x)
            a["viol_rounds"] += bad; a["viol_mag"] += mag
        # honest uncertainty: nominal-90% log interval on each v_i,
        # payoff interval by monotonicity of sqrt utility in v.
        k = 1.645 * sig_obs
        lo_v, hi_v = vhat * math.exp(-k), vhat * math.exp(k)
        x = allocs["constrained_opt"]
        lo_p, hi_p = util(x, lo_v), util(x, hi_v)
        true_p = util(x, v)
        cover += lo_p <= true_p <= hi_p
        width_rel += (hi_p - lo_p) / max(true_p, 1e-9)
        if t < 200:
            certs.append((x.copy(), lo_v, hi_v, lo_p, hi_p))
    out = {p: dict(mean_pay=a["pay"] / rounds,
                   mean_regret_vs_feasible_oracle=a["regret"] / rounds,
                   violation_rate=a["viol_rounds"] / rounds,
                   mean_violation_mag=a["viol_mag"] / rounds)
           for p, a in agg.items()}
    out["_oracle"] = dict(feasible_oracle_pay=oracle_pay / rounds,
                          unconstrained_oracle_pay=unconstr_oracle_pay / rounds,
                          interval_coverage=cover / rounds,
                          interval_rel_width=width_rel / rounds)
    # certificate verification cost (python; Rust numbers in crate bench)
    def verify(cert):
        x, lo_v, hi_v, lo_p, hi_p = cert
        assert np.all(x >= FLOORS - 1e-9) and np.all(x <= CAPS + 1e-9)
        assert abs(x.sum() + RESERVE - B) < 1e-6
        assert abs(util(x, lo_v) - lo_p) < 1e-9
        assert abs(util(x, hi_v) - hi_p) < 1e-9
        return True
    t0 = time.perf_counter()
    reps = 200
    for _ in range(reps):
        for c in certs:
            verify(c)
    out["_cert"] = dict(python_verify_us=(time.perf_counter() - t0)
                        / (reps * len(certs)) * 1e6,
                        cert_floats=5 * N + 2)
    return out

# ---------------------------------------------------------------- B
def exp_b(trials=20000, seed=2):
    """Snap timing: true margin m~N(0,1), obs y~N(m,1). Choose sign.
    Loss 2|m| if wrong, delay cost c per observation, deadline 20."""
    rng = np.random.default_rng(seed)
    res = {}
    for c in (0.005, 0.02, 0.08):
        strat = {"immediate": [], "fixed5": [], "fixed10": [],
                 "deadband0.2": [], "deadband0.4": [], "deadband0.6": [],
                 "deadband0.9": [], "oracle_t1": []}
        times = {k: [] for k in strat}
        for _ in range(trials):
            m = rng.normal()
            y = rng.normal(m, 1.0, 20)
            mean = np.cumsum(y) / np.arange(1, 21)
            def score(t):  # decide at observation t (1-indexed)
                wrong = np.sign(mean[t - 1]) != np.sign(m)
                return -(2 * abs(m) if wrong else 0.0) - c * t
            strat["immediate"].append(score(1)); times["immediate"].append(1)
            strat["fixed5"].append(score(5)); times["fixed5"].append(5)
            strat["fixed10"].append(score(10)); times["fixed10"].append(10)
            for d in (0.2, 0.4, 0.6, 0.9):
                hit = np.nonzero(np.abs(mean) > d)[0]
                t = int(hit[0]) + 1 if len(hit) else 20
                k = f"deadband{d}"
                strat[k].append(score(t)); times[k].append(t)
            strat["oracle_t1"].append(-c); times["oracle_t1"].append(1)
        res[f"c={c}"] = {k: dict(mean_net=float(np.mean(v)),
                                 mean_t=float(np.mean(times[k])))
                         for k, v in strat.items()}
    return res

# ---------------------------------------------------------------- C
def exp_c(rounds=4000, seed=3, switch_cost=0.02):
    """Reallocation deadband: keep previous (feasible) allocation unless
    predicted gain from re-solving exceeds delta. Switching costs
    switch_cost per unit moved (L1/2)."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 0.5, N); logv = mu.copy(); v = np.exp(logv)
    deltas = [0.0, 0.4, 1.0, 2.0, 3.0, 5.0]
    state = {d: dict(x=None, net=0.0, moves=0, regret=0.0) for d in deltas}
    for t in range(rounds):
        logv += -0.05 * (logv - mu) + rng.normal(0, SIG_DRIFT, N)
        if rng.random() < 0.02:
            logv[rng.integers(N)] += rng.normal(0, 0.7)
        v = np.exp(logv)
        vhat = v * np.exp(rng.normal(0, SIG_OBS, N))
        x_new = feasible_opt(vhat)
        oracle = util(feasible_opt(v), v)
        for d in deltas:
            s = state[d]
            if s["x"] is None:
                s["x"] = x_new
            else:
                gain = util(x_new, vhat) - util(s["x"], vhat)
                if gain > d:
                    moved = 0.5 * np.abs(x_new - s["x"]).sum()
                    s["net"] -= switch_cost * moved
                    s["moves"] += 1
                    s["x"] = x_new
            pay = util(s["x"], v)
            s["net"] += pay
            s["regret"] += oracle - pay
    return {f"delta={d}": dict(mean_net=s["net"] / rounds,
                               mean_regret=s["regret"] / rounds,
                               realloc_rate=s["moves"] / rounds)
            for d, s in state.items()}

if __name__ == "__main__":
    a, b, c = exp_a(), exp_b(), exp_c()
    sens = {f"sig={s}": exp_a(rounds=2000, seed=7, sig_obs=s, with_penalty=False)
            for s in (0.05, 0.15, 0.6)}
    print("SENSITIVITY", json.dumps(sens, indent=1))
    # snap robustness: regret vs best non-oracle strategy per delay regime
    strats = [k for k in next(iter(b.values())) if k != "oracle_t1"]
    rob = {k: max(max(v[s]["mean_net"] for s in strats) - v[k]["mean_net"]
                  for v in b.values()) for k in strats}
    print("SNAP worst-regret-across-c", json.dumps(rob, indent=1))
    print(json.dumps({"A": a, "B": b, "C": c}, indent=1))
    print("\n| policy | pay | regret vs feas-oracle | viol rate | viol mag |")
    print("|---|---|---|---|---|")
    for p, r in a.items():
        if p.startswith("_"):
            print(p, r); continue
        print(f"| {p} | {r['mean_pay']:.3f} | "
              f"{r['mean_regret_vs_feasible_oracle']:.3f} | "
              f"{r['violation_rate']:.3f} | {r['mean_violation_mag']:.3f} |")
    for cst, strat in b.items():
        print(f"\nSnap {cst}: " + ", ".join(
            f"{k} net={v['mean_net']:.3f} t={v['mean_t']:.1f}"
            for k, v in strat.items()))
    print("\nRealloc deadband: " + json.dumps(c, indent=1))
