"""1D Enhancement SSP benchmark with CCM-style online policies.

This script keeps the classic discrete transition table but evaluates:
- Naive (always continue until forced stop),
- Cantelli online re-check,
- VaR-online re-check,
- CVaR-online re-check.

Hard settings used by default:
- Budget sweep: B0 in {0, 20, 40, ..., 1000}
- Trials per (alpha, B0, policy): 200
- Base cost + level-dependent recovery overhead on destroy/reset
- Terminal-only reward: 10 * terminal_level
- Cantelli/VaR/CVaR use adaptive online target k*_t from current (state, budget)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np


PolicyName = Literal["naive", "cantelli", "var", "cvar"]


@dataclass(frozen=True)
class RolloutResult:
    terminal_level: int
    terminal_reward: float
    total_cost: float
    violation: float
    steps: int
    episode_length: int
    k_star: int
    k_trace: tuple[int, ...]


@dataclass
class MapleStoryLikeEnv:
    """Finite-state Markov enhancement process with level-dependent continue costs."""

    sr: np.ndarray
    fr: np.ndarray
    dr: np.ndarray
    rr: np.ndarray
    c: np.ndarray
    c0: float = 1.0
    c1: float = 0.6
    lambda_reset: float = 0.25

    def __post_init__(self) -> None:
        self.sr = np.asarray(self.sr, dtype=np.float64)
        self.fr = np.asarray(self.fr, dtype=np.float64)
        self.dr = np.asarray(self.dr, dtype=np.float64)
        self.rr = np.asarray(self.rr, dtype=np.float64)
        self.c = np.asarray(self.c, dtype=np.float64)
        self.N = int(self.c.size)
        if not (self.sr.size == self.fr.size == self.dr.size == self.rr.size == self.c.size):
            raise ValueError("sr/fr/dr/rr/c must have equal lengths.")
        if self.N < 2:
            raise ValueError("Need at least two levels.")

        self.P = build_transition(self.sr, self.fr, self.dr, self.rr)
        self._cdf = np.cumsum(self.P, axis=1)

    def sample_next(self, i: int, rng: np.random.Generator) -> int:
        u = float(rng.random())
        j = int(np.searchsorted(self._cdf[i], u, side="right"))
        if j >= self.N:
            j = self.N - 1
        return j

    def terminal_reward(self, level: int) -> float:
        return float(10.0 * level)

    # Higher refinement level has higher per-step cost; destroy/reset adds level-proportional recovery overhead.
    def base_step_cost(self, state: int) -> float:
        return float(self.c0 + self.c1 * float(state))

    def sample_step_cost(self, state: int, next_state: int) -> float:
        cost = self.base_step_cost(state)
        if int(state) > 0 and int(next_state) == 0:
            cost += float(self.lambda_reset * float((int(state) + 1) ** 2))
        return float(cost)

    def expected_step_cost(self, state: int) -> float:
        s = int(state)
        row = self.P[s]
        costs = np.array([self.sample_step_cost(s, j) for j in range(self.N)], dtype=np.float64)
        return float(np.dot(row, costs))

    def min_continue_cost(self, state: int) -> float:
        return self.base_step_cost(state)


def build_transition(sr: np.ndarray, fr: np.ndarray, dr: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Build NxN transition matrix over levels with row renormalization."""

    n = int(sr.size)
    P = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        probs = np.array([sr[i], fr[i], dr[i], rr[i]], dtype=np.float64)
        probs = np.maximum(probs, 0.0)
        s = float(np.sum(probs))
        if s <= 0.0:
            raise ValueError(f"Invalid transition row at i={i}: zero mass.")
        probs /= s

        up = min(i + 1, n - 1)
        down = max(i - 1, 0)
        destroy = 0
        hold = i

        P[i, up] += float(probs[0])
        P[i, down] += float(probs[1])
        P[i, destroy] += float(probs[2])
        P[i, hold] += float(probs[3])

        row_sum = float(np.sum(P[i]))
        if row_sum <= 0.0:
            raise ValueError(f"Degenerate transition row at i={i}.")
        P[i] /= row_sum
    return P


def compute_moments_threshold(env: MapleStoryLikeEnv, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact moments for cumulative CONTINUE cost until hitting T(k)={i>=k}."""

    k = int(np.clip(k, 0, env.N - 1))
    mu = np.zeros(env.N, dtype=np.float64)
    m2 = np.zeros(env.N, dtype=np.float64)
    sigma = np.zeros(env.N, dtype=np.float64)
    if k <= 0:
        return mu, sigma, m2

    trans = np.arange(k, dtype=np.int64)
    m = int(trans.size)
    P_tt = env.P[np.ix_(trans, trans)]
    A = np.eye(m, dtype=np.float64) - P_tt

    c_t = np.array([env.expected_step_cost(int(i)) for i in trans], dtype=np.float64)
    mu_t = np.linalg.solve(A, c_t)
    mu[:k] = mu_t

    rhs2 = c_t**2 + 2.0 * c_t * (P_tt @ mu_t)
    m2_t = np.linalg.solve(A, rhs2)
    m2[:k] = m2_t
    sigma[:k] = np.sqrt(np.maximum(m2[:k] - mu[:k] ** 2, 0.0))
    return mu, sigma, m2


def precompute_all_threshold_moments(env: MapleStoryLikeEnv) -> tuple[np.ndarray, np.ndarray]:
    """Build full moment tables mu[i,k], sigma[i,k] for all states i and thresholds k."""

    mu_table = np.zeros((env.N, env.N), dtype=np.float64)
    sigma_table = np.zeros((env.N, env.N), dtype=np.float64)
    for k in range(env.N):
        mu_k, sigma_k, _ = compute_moments_threshold(env, k)
        mu_table[:, k] = mu_k
        sigma_table[:, k] = sigma_k
    return mu_table, sigma_table


def _sample_cost_to_threshold(
    env: MapleStoryLikeEnv,
    start_state: int,
    threshold: int,
    rng: np.random.Generator,
    max_steps: int = 100_000,
) -> float:
    """Sample cumulative continue cost until first hit of T(k)={i>=k}."""

    i = int(start_state)
    k = int(threshold)
    if i >= k:
        return 0.0

    total = 0.0
    steps = 0
    while steps < max_steps and i < k:
        nxt = env.sample_next(i, rng)
        total += env.sample_step_cost(i, nxt)
        i = int(nxt)
        steps += 1
    return float(total)


def precompute_var_cvar_tables(
    env: MapleStoryLikeEnv,
    alphas: list[float],
    m_offline: int,
    offline_seed: int,
    table_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], Path]:
    """Offline Monte-Carlo VaR/CVaR tables over (start state i, threshold k)."""

    table_dir.mkdir(parents=True, exist_ok=True)
    alpha_tag = "-".join(f"{a:.2f}" for a in alphas)
    fname = (
        f"var_cvar_tables_N{env.N}_M{int(m_offline)}_seed{int(offline_seed)}"
        f"_c0{env.c0:.3f}_c1{env.c1:.3f}_lr{env.lambda_reset:.3f}_a{alpha_tag}.npz"
    )
    table_path = table_dir / fname

    alpha_keys = [f"{float(a):.2f}" for a in alphas]
    if table_path.exists():
        data = np.load(table_path)
        var_tables = {ak: np.asarray(data[f"var_{ak}"], dtype=np.float64) for ak in alpha_keys}
        cvar_tables = {ak: np.asarray(data[f"cvar_{ak}"], dtype=np.float64) for ak in alpha_keys}
        return var_tables, cvar_tables, table_path

    n = env.N
    var_tables = {ak: np.zeros((n, n), dtype=np.float64) for ak in alpha_keys}
    cvar_tables = {ak: np.zeros((n, n), dtype=np.float64) for ak in alpha_keys}

    for i in range(n):
        for k in range(i, n):
            if i >= k:
                samples = np.zeros(int(m_offline), dtype=np.float64)
            else:
                samples = np.zeros(int(m_offline), dtype=np.float64)
                rng = np.random.default_rng(int(offline_seed + 1_000_000 * i + 10_000 * k))
                for m in range(int(m_offline)):
                    samples[m] = _sample_cost_to_threshold(env=env, start_state=i, threshold=k, rng=rng)

            for alpha, ak in zip(alphas, alpha_keys):
                q = float(np.quantile(samples, float(alpha)))
                tail = samples[samples >= q - 1e-12]
                var_tables[ak][i, k] = q
                cvar_tables[ak][i, k] = float(np.mean(tail)) if tail.size > 0 else q

        # unreachable targets k < i are immediate stop, so certificate 0.
        for k in range(0, i):
            for ak in alpha_keys:
                var_tables[ak][i, k] = 0.0
                cvar_tables[ak][i, k] = 0.0

    save_payload: dict[str, np.ndarray] = {"alphas": np.asarray(alphas, dtype=np.float64)}
    for ak in alpha_keys:
        save_payload[f"var_{ak}"] = var_tables[ak]
        save_payload[f"cvar_{ak}"] = cvar_tables[ak]
    np.savez(table_path, **save_payload)
    return var_tables, cvar_tables, table_path


def select_online_target_cantelli(
    state: int,
    beta: float,
    alpha: float,
    mu_table: np.ndarray,
    sigma_table: np.ndarray,
) -> int:
    """Adaptive online target k*_t from Cantelli certificate."""

    s = int(state)
    kappa = float(np.sqrt(alpha / (1.0 - alpha)))
    cert = mu_table[s, s:] + kappa * sigma_table[s, s:]

    feasible = np.where(cert <= float(beta) + 1e-12)[0]
    if feasible.size == 0:
        return s
    return int(s + feasible[-1])


def select_online_target_from_table(state: int, beta: float, table: np.ndarray) -> int:
    """Adaptive online target k*_t from precomputed VaR/CVaR table."""

    s = int(state)
    cert = table[s, s:]
    feasible = np.where(cert <= float(beta) + 1e-12)[0]
    if feasible.size == 0:
        return s
    return int(s + feasible[-1])


def rollout(
    env: MapleStoryLikeEnv,
    policy: PolicyName,
    B0: float,
    alpha: float,
    mu_table: np.ndarray,
    sigma_table: np.ndarray,
    var_table: np.ndarray | None,
    cvar_table: np.ndarray | None,
    rng: np.random.Generator,
    x0: int = 0,
    max_steps: int = 100_000,
) -> RolloutResult:
    """One episode with online budget update and policy-dependent stop/continue."""

    if policy not in {"naive", "cantelli", "var", "cvar"}:
        raise ValueError(f"Unknown policy: {policy}")

    i = int(x0)
    beta = float(B0)
    total_cost = 0.0
    steps = 0
    k_star = env.N - 1 if policy == "naive" else i
    k_trace: list[int] = []

    while steps < max_steps:
        if i >= env.N - 1:
            break
        if beta < env.min_continue_cost(i):
            break

        if policy == "cantelli":
            k_t = select_online_target_cantelli(
                state=i,
                beta=beta,
                alpha=alpha,
                mu_table=mu_table,
                sigma_table=sigma_table,
            )
            if len(k_trace) == 0:
                k_star = int(k_t)
            k_trace.append(int(k_t))
            if k_t <= i:
                break
        elif policy == "var":
            if var_table is None:
                raise ValueError("var_table is required for policy='var'.")
            k_t = select_online_target_from_table(state=i, beta=beta, table=var_table)
            if len(k_trace) == 0:
                k_star = int(k_t)
            k_trace.append(int(k_t))
            if k_t <= i:
                break
        elif policy == "cvar":
            if cvar_table is None:
                raise ValueError("cvar_table is required for policy='cvar'.")
            k_t = select_online_target_from_table(state=i, beta=beta, table=cvar_table)
            if len(k_trace) == 0:
                k_star = int(k_t)
            k_trace.append(int(k_t))
            if k_t <= i:
                break

        next_i = env.sample_next(i, rng)
        step_cost = env.sample_step_cost(i, next_i)
        total_cost += float(step_cost)
        beta -= float(step_cost)
        i = next_i
        steps += 1

    reward = env.terminal_reward(i)
    violation = float(total_cost > B0 + 1e-12)
    return RolloutResult(
        terminal_level=int(i),
        terminal_reward=float(reward),
        total_cost=float(total_cost),
        violation=violation,
        steps=int(steps),
        episode_length=int(steps),
        k_star=int(k_star),
        k_trace=tuple(k_trace),
    )


def run_sweep(
    env: MapleStoryLikeEnv,
    alphas: list[float],
    budgets: np.ndarray,
    num_trials: int,
    seed: int,
    var_tables: dict[str, np.ndarray],
    cvar_tables: dict[str, np.ndarray],
    debug_budgets: list[int] | None = None,
    x0: int = 0,
) -> tuple[list[dict[str, float]], dict[tuple[str, int, str], list[tuple[int, ...]]]]:
    """Run MC sweep over budgets and policies for each alpha."""

    mu_table, sigma_table = precompute_all_threshold_moments(env)
    debug_budget_set = {int(b) for b in (debug_budgets or [])}

    rows: list[dict[str, float]] = []
    k_trace_records: dict[tuple[str, int, str], list[tuple[int, ...]]] = {}
    policies: tuple[PolicyName, ...] = ("naive", "cantelli", "var", "cvar")
    for a_idx, alpha in enumerate(alphas):
        alpha_tag = f"{float(alpha):.2f}"
        var_table = var_tables[alpha_tag]
        cvar_table = cvar_tables[alpha_tag]
        for b_idx, B0 in enumerate(budgets):
            b_int = int(round(float(B0)))
            for p_idx, policy in enumerate(policies):
                rewards = np.zeros(num_trials, dtype=np.float64)
                costs = np.zeros(num_trials, dtype=np.float64)
                violations = np.zeros(num_trials, dtype=np.float64)
                safe_utilities = np.zeros(num_trials, dtype=np.float64)
                expected_violations = np.zeros(num_trials, dtype=np.float64)
                k0_targets = np.zeros(num_trials, dtype=np.float64)
                avg_k_over_rollout = np.zeros(num_trials, dtype=np.float64)
                episode_lengths = np.zeros(num_trials, dtype=np.float64)
                terminal_levels = np.zeros(num_trials, dtype=np.float64)
                for t in range(num_trials):
                    stream_seed = seed + 10_000_000 * a_idx + 100_000 * b_idx + 1_000 * p_idx + t
                    rng = np.random.default_rng(stream_seed)
                    out = rollout(
                        env=env,
                        policy=policy,
                        B0=float(B0),
                        alpha=float(alpha),
                        mu_table=mu_table,
                        sigma_table=sigma_table,
                        var_table=var_table,
                        cvar_table=cvar_table,
                        rng=rng,
                        x0=x0,
                    )
                    rewards[t] = out.terminal_reward
                    costs[t] = out.total_cost
                    violations[t] = out.violation
                    safe_utilities[t] = out.terminal_reward * float(out.total_cost <= float(B0) + 1e-12)
                    expected_violations[t] = max(float(out.total_cost) - float(B0), 0.0)
                    k0_targets[t] = float(out.k_star)
                    episode_lengths[t] = float(out.episode_length)
                    terminal_levels[t] = float(out.terminal_level)
                    if policy in {"cantelli", "var", "cvar"}:
                        if len(out.k_trace) > 0:
                            avg_k_over_rollout[t] = float(np.mean(np.asarray(out.k_trace, dtype=np.float64)))
                        else:
                            avg_k_over_rollout[t] = float(out.terminal_level)
                    else:
                        avg_k_over_rollout[t] = float(env.N - 1)
                    if policy in {"cantelli", "var", "cvar"} and b_int in debug_budget_set:
                        key = (alpha_tag, b_int, str(policy))
                        if key not in k_trace_records:
                            k_trace_records[key] = []
                        k_trace_records[key].append(out.k_trace)

                rows.append(
                    {
                        "alpha": float(alpha),
                        "B0": float(B0),
                        "policy": policy,
                        "k_star": float(np.mean(k0_targets)),
                        "mean_reward": float(np.mean(rewards)),
                        "mean_cost": float(np.mean(costs)),
                        "var_cost": float(np.var(costs, ddof=1)) if num_trials > 1 else 0.0,
                        "var_reward": float(np.var(rewards, ddof=1)) if num_trials > 1 else 0.0,
                        "safe_utility": float(np.mean(safe_utilities)),
                        "pb_hat": float(np.mean(1.0 - violations)),
                        "expected_violation": float(np.mean(expected_violations)),
                        "violation_rate": float(np.mean(violations)),
                        "avg_k_t": float(np.mean(avg_k_over_rollout)),
                        "mean_episode_length": float(np.mean(episode_lengths)),
                        "mean_terminal_level": float(np.mean(terminal_levels)),
                    }
                )
    return rows, k_trace_records


def _extract_series(rows: list[dict[str, float]], alpha: float, policy: PolicyName, key: str) -> tuple[np.ndarray, np.ndarray]:
    filt = [r for r in rows if abs(float(r["alpha"]) - alpha) < 1e-12 and r["policy"] == policy]
    filt = sorted(filt, key=lambda r: float(r["B0"]))
    x = np.array([float(r["B0"]) for r in filt], dtype=np.float64)
    y = np.array([float(r[key]) for r in filt], dtype=np.float64)
    return x, y


def _smooth_curve(x: np.ndarray, y: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Simple moving-average smoothing on x-sorted points."""

    if x.size == 0:
        return x, y
    idx = np.argsort(x)
    xs = x[idx]
    ys = y[idx]
    if xs.size < 3 or window <= 1:
        return xs, ys

    w = int(max(1, min(window, xs.size)))
    kernel = np.ones(w, dtype=np.float64) / float(w)
    ys_smooth = np.convolve(ys, kernel, mode="same")
    return xs, ys_smooth


def plot_results(
    rows: list[dict[str, float]],
    alphas: list[float],
    out_dir: Path,
) -> None:
    """Create requested comparison plots for Cantelli/VaR/CVaR/Naive."""

    colors = {"naive": "tab:red", "cantelli": "tab:blue", "var": "tab:orange", "cvar": "tab:green"}
    labels = {"naive": "Naive", "cantelli": "Cantelli", "var": "VaR-online", "cvar": "CVaR-online"}

    for alpha in alphas:
        a_tag = f"{alpha:.2f}"

        fig1, ax1 = plt.subplots(1, 1, figsize=(8.0, 4.6), constrained_layout=True)
        for p in ("cantelli", "var", "cvar", "naive"):
            x, y = _extract_series(rows, alpha=alpha, policy=p, key="safe_utility")
            ax1.plot(x, y, linewidth=2.0, alpha=0.95, color=colors[p], label=labels[p])
        ax1.set_title(f"Budget vs Safe Utility (alpha={alpha:.2f})")
        ax1.set_xlabel("Initial budget B0")
        ax1.set_ylabel("safe_utility")
        ax1.grid(alpha=0.3)
        ax1.legend(loc="best")
        fig1.savefig(out_dir / f"budget_vs_safe_utility_alpha{a_tag}.png", dpi=180)
        plt.close(fig1)

        fig2, ax2 = plt.subplots(1, 1, figsize=(8.0, 4.6), constrained_layout=True)
        for p in ("cantelli", "var", "cvar", "naive"):
            x, y = _extract_series(rows, alpha=alpha, policy=p, key="pb_hat")
            ax2.plot(x, y, linewidth=2.0, alpha=0.95, color=colors[p], label=labels[p])
        ax2.axhline(float(alpha), color="black", linestyle="--", linewidth=1.2, label=f"alpha={alpha:.2f}")
        ax2.set_title(f"Budget vs pb_hat (alpha={alpha:.2f})")
        ax2.set_xlabel("Initial budget B0")
        ax2.set_ylabel("pb_hat")
        ax2.set_ylim(-0.02, 1.02)
        ax2.grid(alpha=0.3)
        ax2.legend(loc="best")
        fig2.savefig(out_dir / f"budget_vs_pbhat_alpha{a_tag}.png", dpi=180)
        plt.close(fig2)

        fig3, ax3 = plt.subplots(1, 1, figsize=(8.0, 4.6), constrained_layout=True)
        for p in ("cantelli", "var", "cvar", "naive"):
            x, y = _extract_series(rows, alpha=alpha, policy=p, key="expected_violation")
            ax3.plot(x, y, linewidth=2.0, alpha=0.95, color=colors[p], label=labels[p])
        ax3.set_title(f"Budget vs Expected Violation (alpha={alpha:.2f})")
        ax3.set_xlabel("Initial budget B0")
        ax3.set_ylabel("expected_violation")
        ax3.grid(alpha=0.3)
        ax3.legend(loc="best")
        fig3.savefig(out_dir / f"budget_vs_expected_violation_alpha{a_tag}.png", dpi=180)
        plt.close(fig3)

        fig4, ax4 = plt.subplots(1, 1, figsize=(8.0, 4.6), constrained_layout=True)
        for p in ("cantelli", "var", "cvar", "naive"):
            x, y = _extract_series(rows, alpha=alpha, policy=p, key="var_cost")
            ax4.plot(x, y, linewidth=2.0, alpha=0.95, color=colors[p], label=labels[p])
        ax4.set_title(f"Budget vs Cost Variance (alpha={alpha:.2f})")
        ax4.set_xlabel("Initial budget B0")
        ax4.set_ylabel("var_cost")
        ax4.grid(alpha=0.3)
        ax4.legend(loc="best")
        fig4.savefig(out_dir / f"budget_vs_var_cost_alpha{a_tag}.png", dpi=180)
        plt.close(fig4)

        fig5, ax5 = plt.subplots(1, 1, figsize=(8.0, 4.6), constrained_layout=True)
        for p in ("cantelli", "var", "cvar", "naive"):
            x, y = _extract_series(rows, alpha=alpha, policy=p, key="var_reward")
            ax5.plot(x, y, linewidth=2.0, alpha=0.95, color=colors[p], label=labels[p])
        ax5.set_title(f"Budget vs Reward Variance (alpha={alpha:.2f})")
        ax5.set_xlabel("Initial budget B0")
        ax5.set_ylabel("var_reward")
        ax5.grid(alpha=0.3)
        ax5.legend(loc="best")
        fig5.savefig(out_dir / f"budget_vs_var_reward_alpha{a_tag}.png", dpi=180)
        plt.close(fig5)

        # Pareto: cost variance vs safe utility
        fig6, ax6 = plt.subplots(1, 1, figsize=(8.0, 4.8), constrained_layout=True)
        for p in ("cantelli", "var", "cvar", "naive"):
            x, y = _extract_series(rows, alpha=alpha, policy=p, key="var_cost")
            _, j = _extract_series(rows, alpha=alpha, policy=p, key="safe_utility")
            ax6.scatter(x, j, s=22, alpha=0.55, color=colors[p], label=f"{labels[p]} points")
            sx, sy = _smooth_curve(x, j, window=5)
            ax6.plot(sx, sy, linewidth=2.1, alpha=0.95, color=colors[p], label=f"{labels[p]} smooth")
        ax6.set_title(f"Pareto: VarC vs J_safe (alpha={alpha:.2f})")
        ax6.set_xlabel("VarC(B0)")
        ax6.set_ylabel("J_safe(B0)")
        ax6.grid(alpha=0.3)
        ax6.legend(loc="best", fontsize=8)
        fig6.savefig(out_dir / f"pareto_varc_vs_jsafe_alpha{a_tag}.png", dpi=180)
        plt.close(fig6)


def _summarize_k_traces(traces: list[tuple[int, ...]], n_levels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build histogram and per-time mean target from recorded k*_t traces."""

    hist = np.zeros(n_levels, dtype=np.float64)
    max_len = max((len(t) for t in traces), default=0)
    if max_len == 0:
        return hist, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    sums = np.zeros(max_len, dtype=np.float64)
    counts = np.zeros(max_len, dtype=np.float64)
    for trace in traces:
        for t, k in enumerate(trace):
            if 0 <= int(k) < n_levels:
                hist[int(k)] += 1.0
            sums[t] += float(k)
            counts[t] += 1.0

    total = float(np.sum(hist))
    if total > 0.0:
        hist /= total

    avg = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0.0)
    return hist, avg, counts


def write_ktrace_csv(
    k_trace_records: dict[tuple[str, int, str], list[tuple[int, ...]]],
    n_levels: int,
    out_dir: Path,
) -> None:
    """Write histogram and per-step mean k*_t diagnostics."""

    hist_path = out_dir / "adaptive_target_histogram.csv"
    step_path = out_dir / "adaptive_target_mean_over_time.csv"

    with hist_path.open("w", newline="", encoding="utf-8") as f_hist:
        writer = csv.DictWriter(f_hist, fieldnames=["alpha", "B0", "policy", "k", "freq"])
        writer.writeheader()
        for (alpha_tag, b0, policy), traces in sorted(k_trace_records.items()):
            hist, _, _ = _summarize_k_traces(traces, n_levels)
            for k in range(n_levels):
                writer.writerow(
                    {
                        "alpha": alpha_tag,
                        "B0": int(b0),
                        "policy": policy,
                        "k": int(k),
                        "freq": float(hist[k]),
                    }
                )

    with step_path.open("w", newline="", encoding="utf-8") as f_step:
        writer = csv.DictWriter(f_step, fieldnames=["alpha", "B0", "policy", "t", "mean_k", "count"])
        writer.writeheader()
        for (alpha_tag, b0, policy), traces in sorted(k_trace_records.items()):
            _, avg, cnt = _summarize_k_traces(traces, n_levels)
            for t in range(avg.size):
                writer.writerow(
                    {
                        "alpha": alpha_tag,
                        "B0": int(b0),
                        "policy": policy,
                        "t": int(t),
                        "mean_k": float(avg[t]),
                        "count": float(cnt[t]),
                    }
                )


def plot_adaptive_target_debug(
    k_trace_records: dict[tuple[str, int, str], list[tuple[int, ...]]],
    alphas: list[float],
    debug_budgets: list[int],
    n_levels: int,
    out_dir: Path,
) -> None:
    """Plot adaptive target diagnostics for selected budgets."""

    for alpha in alphas:
        alpha_tag = f"{float(alpha):.2f}"
        for b0 in debug_budgets:
            mean_traces = k_trace_records.get((alpha_tag, int(b0), "mean"), [])
            cantelli_traces = k_trace_records.get((alpha_tag, int(b0), "cantelli"), [])
            if not mean_traces and not cantelli_traces:
                continue

            hist_mean, avg_mean, cnt_mean = _summarize_k_traces(mean_traces, n_levels)
            hist_cant, avg_cant, cnt_cant = _summarize_k_traces(cantelli_traces, n_levels)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

            ks = np.arange(n_levels, dtype=np.int64)
            width = 0.42
            ax1.bar(ks - width / 2.0, hist_mean, width=width, alpha=0.75, label="Mean-only")
            ax1.bar(ks + width / 2.0, hist_cant, width=width, alpha=0.75, label="Cantelli")
            ax1.set_title(f"k*_t Histogram (alpha={alpha_tag}, B0={int(b0)})")
            ax1.set_xlabel("Target level k")
            ax1.set_ylabel("Frequency")
            ax1.set_xticks(ks)
            ax1.grid(alpha=0.25)
            ax1.legend(loc="best")

            if avg_mean.size > 0:
                t_mean = np.arange(avg_mean.size, dtype=np.int64)
                ax2.plot(t_mean, avg_mean, color="tab:orange", label="Mean-only")
            if avg_cant.size > 0:
                t_cant = np.arange(avg_cant.size, dtype=np.int64)
                ax2.plot(t_cant, avg_cant, color="tab:blue", label="Cantelli")
            ax2.set_title(f"Avg k*_t Over Time (alpha={alpha_tag}, B0={int(b0)})")
            ax2.set_xlabel("Decision step t")
            ax2.set_ylabel("Average chosen target")
            ax2.grid(alpha=0.25)
            ax2.legend(loc="best")

            fig.savefig(out_dir / f"adaptive_kstar_alpha{alpha_tag}_B{int(b0)}.png", dpi=180)
            plt.close(fig)

            mean_count = int(np.sum(cnt_mean[:1])) if cnt_mean.size > 0 else 0
            cant_count = int(np.sum(cnt_cant[:1])) if cnt_cant.size > 0 else 0
            print(
                f"[k*_t debug] alpha={alpha_tag}, B0={int(b0)}: "
                f"mean_rollouts={mean_count}, cantelli_rollouts={cant_count}"
            )


def _write_csv(rows: list[dict[str, float]], out_csv: Path) -> None:
    fields = [
        "alpha",
        "B0",
        "policy",
        "k_star",
        "avg_k_t",
        "mean_reward",
        "var_reward",
        "mean_cost",
        "var_cost",
        "safe_utility",
        "pb_hat",
        "expected_violation",
        "violation_rate",
        "mean_episode_length",
        "mean_terminal_level",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def _print_selected_budget_summary(rows: list[dict[str, float]], alphas: list[float], selected: list[int]) -> None:
    print("\n=== Selected Budget Summary ===")
    for alpha in alphas:
        alpha_rows = [r for r in rows if abs(float(r["alpha"]) - alpha) < 1e-12]
        available_budgets = sorted({int(round(float(r["B0"]))) for r in alpha_rows})
        print(f"\nalpha={alpha:.2f}")
        print("B_req B_use policy      mean_reward   mean_cost    var_cost   pb_hat   exp_violation")
        print("--------------------------------------------------------------------------------------")
        for B0_req in selected:
            if not available_budgets:
                continue
            B0 = min(available_budgets, key=lambda b: abs(b - int(B0_req)))
            for policy in ("naive", "cantelli", "var", "cvar"):
                hit = next(
                    (
                        r
                        for r in alpha_rows
                        if abs(float(r["alpha"]) - alpha) < 1e-12
                        and int(round(float(r["B0"]))) == int(B0)
                        and r["policy"] == policy
                    ),
                    None,
                )
                if hit is None:
                    continue
                print(
                    f"{int(B0_req):5d} "
                    f"{int(B0):5d} "
                    f"{policy:9s} "
                    f"{float(hit['mean_reward']):12.4f} "
                    f"{float(hit['mean_cost']):11.4f} "
                    f"{float(hit['var_cost']):11.4f} "
                    f"{float(hit['pb_hat']):8.4f} "
                    f"{float(hit['expected_violation']):14.4f}"
                )

        print("Highlight budgets where Cantelli pb>=alpha and dominates VaR/CVaR in safe_utility:")
        for B0_req in selected:
            if not available_budgets:
                continue
            B0 = min(available_budgets, key=lambda b: abs(b - int(B0_req)))
            cant = next((r for r in alpha_rows if int(round(float(r["B0"]))) == int(B0) and r["policy"] == "cantelli"), None)
            varp = next((r for r in alpha_rows if int(round(float(r["B0"]))) == int(B0) and r["policy"] == "var"), None)
            cvarp = next((r for r in alpha_rows if int(round(float(r["B0"]))) == int(B0) and r["policy"] == "cvar"), None)
            if cant is None or varp is None or cvarp is None:
                continue
            cond = (
                float(cant["pb_hat"]) >= float(alpha)
                and float(cant["safe_utility"]) > float(varp["safe_utility"])
                and float(cant["safe_utility"]) > float(cvarp["safe_utility"])
            )
            if cond:
                print(
                    f"  B={int(B0_req):4d} (use {int(B0):4d}) | "
                    f"Cantelli su={float(cant['safe_utility']):.2f}, pb={float(cant['pb_hat']):.3f} | "
                    f"VaR su={float(varp['safe_utility']):.2f}, CVaR su={float(cvarp['safe_utility']):.2f}"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MapleStory-like 1D SSP benchmark with CCM policies.")
    parser.add_argument("--num_trials", type=int, default=200, help="MC trials per (alpha, B0, policy).")
    parser.add_argument("--m_offline", type=int, default=5000, help="Offline MC samples per (i,k) for VaR/CVaR tables.")
    parser.add_argument("--seed", type=int, default=20260221, help="Base RNG seed.")
    parser.add_argument("--offline_seed", type=int, default=20260221, help="Seed for offline VaR/CVaR table generation.")
    parser.add_argument("--b_min", type=int, default=0, help="Minimum initial budget.")
    parser.add_argument("--b_max", type=int, default=1000, help="Maximum initial budget.")
    parser.add_argument("--b_step", type=int, default=20, help="Budget sweep step size.")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.95, 0.99], help="Alpha list.")
    parser.add_argument("--lambda_reset", type=float, default=0.25, help="Reset recovery multiplier.")
    parser.add_argument(
        "--debug_budgets",
        type=int,
        nargs="+",
        default=[50, 100, 200, 500, 800],
        help="Budgets where adaptive k*_t diagnostics are logged/plotted.",
    )
    parser.add_argument("--out_dir", type=str, default="MapleStory", help="Base output folder.")
    parser.add_argument("--table_dir", type=str, default="MapleStory/offline_tables", help="Directory for cached VaR/CVaR tables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    sr = np.array([1, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0], dtype=np.float64)
    fr = np.array([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.025], dtype=np.float64)
    dr = np.array([0, 0.05, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.025], dtype=np.float64)
    rr = np.array([0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.95], dtype=np.float64)
    c = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float64)

    env = MapleStoryLikeEnv(sr=sr, fr=fr, dr=dr, rr=rr, c=c)
    env.lambda_reset = float(args.lambda_reset)
    if int(args.b_step) <= 0:
        raise ValueError("--b_step must be a positive integer.")
    budgets = np.arange(int(args.b_min), int(args.b_max) + 1, int(args.b_step), dtype=np.int64)
    if budgets.size == 0 or int(budgets[-1]) != int(args.b_max):
        budgets = np.append(budgets, int(args.b_max))
    var_tables, cvar_tables, table_path = precompute_var_cvar_tables(
        env=env,
        alphas=[float(a) for a in args.alphas],
        m_offline=int(args.m_offline),
        offline_seed=int(args.offline_seed),
        table_dir=Path(args.table_dir),
    )

    rows, _ = run_sweep(
        env=env,
        alphas=[float(a) for a in args.alphas],
        budgets=budgets,
        num_trials=int(args.num_trials),
        seed=int(args.seed),
        var_tables=var_tables,
        cvar_tables=cvar_tables,
        debug_budgets=[int(b) for b in args.debug_budgets],
        x0=0,
    )

    _write_csv(rows, out_dir / "maplestory_like_results.csv")
    plot_results(rows, [float(a) for a in args.alphas], out_dir)
    _print_selected_budget_summary(rows, [float(a) for a in args.alphas], selected=[int(b) for b in args.debug_budgets])
    print(
        "\nCompute-cost note: VaR/CVaR policies require offline Monte-Carlo table precomputation; "
        "Cantelli uses moment linear solves only."
    )
    print(f"Offline tables: {table_path}")
    print(f"\nSaved outputs in: {out_dir}")


if __name__ == "__main__":
    main()
