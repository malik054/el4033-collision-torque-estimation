"""modul observer GMO buat estimasi torsi kolisi robot 2R planar"""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from dynamics import COLUMNS, DT, NOMINAL, simulate

# default parameter ngikut extended.py biar angkanya sinkron
DEFAULT_GAIN = 40.0
BLOCK_FPR = 0.05
PERSIST_CANDIDATES = (1, 3, 5, 8, 12)
GAIN_SWEEP = (10, 20, 40, 60, 80, 100)

# skenario disamain sama manifest_extended.json dan extended.py
SCENARIOS = {
    "nominal": {},
    "mass_minus15": {"mass_scale": 0.85},
    "mass_plus15": {"mass_scale": 1.15},
    "noise3": {"noise_scale": 3.0},
    "weak": {"torque_range": (0.2, 0.8)},
    "strong": {"torque_range": (3.0, 5.0)},
    "short": {"duration_range": (0.01, 0.025)},
    "half_sine": {"shape": "sine"},
    "joint1_only": {"joint_mode": "joint1"},
    "joint2_only": {"joint_mode": "joint2"},
    "combined_light": {"mass_scale": 0.85, "noise_scale": 3.0},
    "combined_heavy": {"mass_scale": 1.15, "noise_scale": 3.0},
    "asymmetric_friction": {"mass_scale": 1.1, "mass2_scale": 0.85, "damping_scale": 1.5},
    "unseen_mass25": {"mass_scale": 1.25},
}


def mass_matrix(q2, robot=NOMINAL):
    """matriks inersia M(q) buat 2R planar"""
    a, b, d = robot.inertia_terms
    c2 = math.cos(q2)
    return np.array([
        [a + 2.0 * b * c2, d + b * c2],
        [d + b * c2, d],
    ], dtype=float)


def coriolis_matrix(q2, dq1, dq2, robot=NOMINAL):
    """matriks coriolis C(q, dq) versi christoffel biar M_dot - 2C skew-symmetric"""
    _, b, _ = robot.inertia_terms
    h = b * math.sin(q2)
    return np.array([
        [-h * dq2, -h * (dq1 + dq2)],
        [h * dq1, 0.0],
    ], dtype=float)


def momentum_and_beta(q1, q2, dq1, dq2, robot=NOMINAL):
    """hitung p = M(q) dq dan beta = g(q) + F(dq) - C^T(q, dq) dq untuk satu sampel"""
    a, b, d = robot.inertia_terms
    coupling = b * math.cos(q2)
    h = b * math.sin(q2)

    p1 = (a + 2.0 * coupling) * dq1 + (d + coupling) * dq2
    p2 = (d + coupling) * dq1 + d * dq2

    g1, g2 = robot.gravity_torque(q1, q2)
    # redaman viscous ikut dimasukin sesuai persamaan plant di dynamics.py
    # hasil aljabar C^T * dq cuma [0, -h * dq1 * (dq1 + dq2)]
    beta1 = g1 + robot.damping * dq1
    beta2 = g2 + h * dq1 * (dq1 + dq2) + robot.damping * dq2
    return p1, p2, beta1, beta2


def load_rollout_csv(path):
    """baca CSV sesuai urutan kolom COLUMNS di dynamics.py"""
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or tuple(reader.fieldnames) != COLUMNS:
            raise ValueError(f"header CSV ga sesuai dynamics.COLUMNS: {reader.fieldnames}")
        rows = [[float(r[col]) for col in COLUMNS] for r in reader]
    return np.asarray(rows, dtype=float)


def gmo(run, gain=DEFAULT_GAIN, robot=NOMINAL, dt=DT):
    """implementasi batch GMO dengan integrator forward euler"""
    run = np.asarray(run, dtype=float)
    if run.ndim != 2 or run.shape[1] < 7:
        raise ValueError("format array minimal 7 kolom: t, q1, q2, dq1, dq2, tau_m1, tau_m2")

    a, b, d = robot.inertia_terms
    q1, q2 = run[:, 1], run[:, 2]
    dq1, dq2 = run[:, 3], run[:, 4]
    tau = run[:, 5:7]

    coupling = b * np.cos(q2)
    h = b * np.sin(q2)
    p = np.column_stack([
        (a + 2.0 * coupling) * dq1 + (d + coupling) * dq2,
        (d + coupling) * dq1 + d * dq2,
    ])
    g1, g2 = robot.gravity_torque(q1, q2)
    # rhs = tau_m + C^T dq - g(q) - F(dq)
    rhs = np.column_stack([
        tau[:, 0] - g1 - robot.damping * dq1,
        tau[:, 1] - g2 - h * dq1 * (dq1 + dq2) - robot.damping * dq2,
    ])

    k_o = float(gain)
    out = np.empty_like(p, dtype=float)
    integral = np.zeros(2, dtype=float)
    # p0 wajib dikurangin karena kecepatan awal di dynamics.py ga nol
    p0 = p[0]
    for k in range(len(run)):
        r = k_o * (p[k] - p0 - integral)
        out[k] = r
        integral = integral + dt * (rhs[k] + r)
    return out


def filtered_external(run, gain=DEFAULT_GAIN, dt=DT):
    """referensi torsi kolisi ideal setelah lewat LPF orde 1: r_dot = K_O * (tau_ext - r)"""
    ext = np.asarray(run, dtype=float)[:, 7:9]
    out = np.zeros_like(ext, dtype=float)
    state = np.zeros(2, dtype=float)
    k_o = float(gain)
    for k in range(1, len(ext)):
        state = state + dt * k_o * (ext[k - 1] - state)
        out[k] = state
    return out


class GMOStream:
    """versi online per sampel, cocok dipake di streaming.py / extended.py"""

    def __init__(self, gain=DEFAULT_GAIN, robot=NOMINAL, dt=DT):
        self.gain = float(gain)
        self.robot = robot
        self.dt = float(dt)
        self.p0 = None
        self.integral = np.zeros(2, dtype=float)

    def reset(self):
        self.p0 = None
        self.integral.fill(0.0)

    def step(self, sample):
        # input sample berurutan: q1, q2, dq1, dq2, tau_m1, tau_m2 (run[k, 1:7])
        q1, q2, dq1, dq2, tau1, tau2 = (float(x) for x in sample)
        p1, p2, beta1, beta2 = momentum_and_beta(q1, q2, dq1, dq2, self.robot)
        if self.p0 is None:
            self.p0 = np.array([p1, p2], dtype=float)

        r1 = self.gain * (p1 - self.p0[0] - self.integral[0])
        r2 = self.gain * (p2 - self.p0[1] - self.integral[1])
        self.integral[0] += self.dt * (tau1 - beta1 + r1)
        self.integral[1] += self.dt * (tau2 - beta2 + r2)
        return np.array([r1, r2], dtype=float)


def residual_score(est):
    return np.max(np.abs(est), axis=1)


def sustained(scores, persistence):
    # alarm aktif cuma kalo residual di atas threshold selama n sampel berturut-turut
    if persistence <= 1:
        return scores.copy()
    return np.r_[np.full(persistence - 1, -np.inf), sliding_window_view(scores, persistence).min(axis=1)]


def calibrate_threshold(clean_scores, persistence, fpr=BLOCK_FPR, block_len=1000):
    maxima = np.concatenate([
        sustained(s, persistence).reshape(-1, block_len).max(axis=1)
        for s in clean_scores
    ])
    return float(np.quantile(maxima, 1.0 - fpr, method="higher"))


def alarm_metrics(scores, active, persistence, threshold, dt=DT):
    alarms = sustained(scores, persistence) > threshold
    rising = alarms & ~np.r_[False, alarms[:-1]]
    edges = np.diff(active.astype(int), prepend=0, append=0)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    delays = []
    for start, end in zip(starts, ends):
        hits = np.flatnonzero(rising[start:end])
        if len(hits):
            delays.append(float(hits[0] * dt * 1000.0))

    quiet = ~active
    return {
        "detected": len(delays),
        "events": len(starts),
        "delay_ms": delays,
        "outside_alarm_pct": float(100.0 * alarms[quiet].mean()),
        "outside_onsets": int((rising & quiet).sum()),
        "quiet_seconds": float(quiet.sum() * dt),
        "onsets": int(rising.sum()),
        "block_alarm_pct": float(100.0 * alarms.reshape(-1, 1000).any(axis=1).mean()),
    }


def evaluate_rollout(est, run, clean_est, gain, persistence, threshold):
    active = run[:, 9].astype(bool)
    ref = filtered_external(run, gain)
    err_filt = est[active] - ref[active]
    err_raw = est[active] - run[active, 7:9]
    stat = alarm_metrics(residual_score(est), active, persistence, threshold)
    clean_stat = alarm_metrics(
        residual_score(clean_est), np.zeros(len(clean_est), dtype=bool), persistence, threshold
    )
    return {
        "rmse": float(np.sqrt(np.mean(err_filt**2))),
        "mae": float(np.mean(np.abs(err_filt))),
        "raw_rmse": float(np.sqrt(np.mean(err_raw**2))),
        "clean_rmse": float(np.sqrt(np.mean(clean_est**2))),
        "clean_alarm_pct": clean_stat["outside_alarm_pct"],
        "clean_onsets_per_min": clean_stat["onsets"] * 60.0 / (len(clean_est) * DT),
        "clean_block_alarm_pct": clean_stat["block_alarm_pct"],
        **stat,
    }


def summarize_rows(rows):
    keys = (
        "rmse", "mae", "raw_rmse", "clean_rmse",
        "clean_alarm_pct", "clean_onsets_per_min",
        "clean_block_alarm_pct", "outside_alarm_pct",
    )
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
    delays = [d for r in rows for d in r["delay_ms"]]
    out.update({
        "detected": sum(r["detected"] for r in rows),
        "events": sum(r["events"] for r in rows),
        "delay_ms": float(np.mean(delays)) if delays else None,
        "outside_onsets_per_min": float(
            sum(r["outside_onsets"] for r in rows) * 60.0 / sum(r["quiet_seconds"] for r in rows)
        ),
    })
    return out


def verify_math_properties(robot=NOMINAL):
    # cek sifat skew-symmetric M_dot - 2C dan bentuk ringkas C^T dq
    rng = np.random.default_rng(42)
    eps = 1e-7
    max_skew_err = 0.0
    max_ct_err = 0.0
    _, b, _ = robot.inertia_terms
    for _ in range(50):
        q2 = float(rng.uniform(-np.pi, np.pi))
        dq1 = float(rng.uniform(-3.0, 3.0))
        dq2 = float(rng.uniform(-3.0, 3.0))
        m_dot = (mass_matrix(q2 + eps * dq2, robot) - mass_matrix(q2 - eps * dq2, robot)) / (2.0 * eps)
        c_mat = coriolis_matrix(q2, dq1, dq2, robot)
        skew = m_dot - 2.0 * c_mat
        max_skew_err = max(max_skew_err, float(np.max(np.abs(skew + skew.T))))

        ct_from_mat = c_mat.T @ np.array([dq1, dq2])
        h = b * math.sin(q2)
        ct_closed = np.array([0.0, -h * dq1 * (dq1 + dq2)])
        max_ct_err = max(max_ct_err, float(np.max(np.abs(ct_from_mat - ct_closed))))
    return {"max_skew_symmetry_error": max_skew_err, "max_ct_dq_error": max_ct_err}


def benchmark_streaming(run, gain=DEFAULT_GAIN):
    stream = GMOStream(gain)
    times_us = np.empty(len(run), dtype=float)
    stream_out = np.empty((len(run), 2), dtype=float)
    for k, row in enumerate(run):
        t0 = perf_counter_ns()
        stream_out[k] = stream.step(row[1:7])
        times_us[k] = (perf_counter_ns() - t0) / 1000.0
    batch_out = gmo(run, gain)
    max_diff = float(np.max(np.abs(stream_out - batch_out)))
    if max_diff > 1e-9:
        raise RuntimeError(f"hasil batch dan stream beda: {max_diff}")
    return {
        "median_us": float(np.median(times_us)),
        "p95_us": float(np.percentile(times_us, 95)),
        "p99_us": float(np.percentile(times_us, 99)),
        "max_us": float(np.max(times_us)),
        "over_1ms_pct": float(100.0 * np.mean(times_us > 1000.0)),
        "max_batch_stream_diff": max_diff,
    }


def tune_persistence(gain, cal_runs, dev_pairs):
    cal_scores = [residual_score(gmo(r, gain)) for r in cal_runs]
    dev_records = [(gmo(r, gain), r, gmo(c, gain)) for pairs in dev_pairs.values() for r, c in pairs]
    trials = []
    for n in PERSIST_CANDIDATES:
        th = calibrate_threshold(cal_scores, n, BLOCK_FPR)
        rows = [evaluate_rollout(est, r, c_est, gain, n, th) for est, r, c_est in dev_records]
        recall = sum(x["detected"] for x in rows) / sum(x["events"] for x in rows)
        clean_alarm = float(np.mean([x["clean_alarm_pct"] for x in rows]))
        cost = 1.0 - recall + 0.25 * (clean_alarm / 100.0)
        trials.append({
            "persistence": n,
            "threshold": th,
            "dev_recall": float(recall),
            "dev_clean_alarm_pct": clean_alarm,
            "dev_cost": float(cost),
        })
    best = min(trials, key=lambda x: (x["dev_cost"], x["persistence"]))
    return best, trials


def sweep_gain(cal_runs, test_pairs, persistence):
    results = []
    for k_o in GAIN_SWEEP:
        cal_scores = [residual_score(gmo(r, k_o)) for r in cal_runs]
        th = calibrate_threshold(cal_scores, persistence, BLOCK_FPR)
        rows = [
            evaluate_rollout(gmo(r, k_o), r, gmo(c, k_o), k_o, persistence, th)
            for r, c in test_pairs
        ]
        s = summarize_rows(rows)
        # konstanta waktu tau = 1 / K_O (ms), makin gede K_O makin cepet tapi noise naik
        results.append({
            "gain": k_o,
            "tau_ms": 1000.0 / k_o,
            "threshold": th,
            "rmse_mean": s["rmse"]["mean"],
            "raw_rmse_mean": s["raw_rmse"]["mean"],
            "clean_rmse_mean": s["clean_rmse"]["mean"],
            "detected": s["detected"],
            "events": s["events"],
            "delay_ms": s["delay_ms"],
        })
    return results


def save_plots(out_dir, gain, threshold, persistence, sample_nom, sample_mass, sweep_res):
    # plot 1: perbandingan respons torsi nominal vs mass mismatch +15%
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, layout="constrained")
    for col, (title, run) in enumerate([
        ("Nominal (m = 1.00)", sample_nom),
        ("Mass Mismatch (+15%)", sample_mass),
    ]):
        t = run[:, 0]
        r_est = gmo(run, gain)
        r_ref = filtered_external(run, gain)
        for j in range(2):
            ax = axes[j, col]
            ax.plot(t, run[:, 7 + j], color="0.65", lw=1.0, label="tau_ext raw")
            ax.plot(t, r_ref[:, j], "k--", lw=1.1, label="tau_ext filtered")
            ax.plot(t, r_est[:, j], color="#1f77b4", lw=1.1, label=f"GMO (K_O={gain:g})")
            ax.axhline(threshold, color="#d62728", ls=":", lw=0.9, label="threshold" if j == 0 else None)
            ax.axhline(-threshold, color="#d62728", ls=":", lw=0.9)
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel(f"Joint {j + 1} torque (N m)")
            if j == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Time (s)")
    axes[0, 0].legend(loc="upper right", fontsize=8, ncol=2)
    fig.suptitle(f"GMO Baseline Response (K_O={gain:g}, n={persistence}, th={threshold:.3f} N m)")
    fig.savefig(out_dir / "gmo_baseline_response.png", dpi=200)
    plt.close(fig)

    # plot 2: trade-off tuning gain K_O (noise RMSE vs delay & detection)
    gains = [x["gain"] for x in sweep_res]
    clean_rmse = [x["clean_rmse_mean"] for x in sweep_res]
    raw_rmse = [x["raw_rmse_mean"] for x in sweep_res]
    delays = [x["delay_ms"] if x["delay_ms"] is not None else np.nan for x in sweep_res]
    recall = [100.0 * x["detected"] / x["events"] for x in sweep_res]

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    axs[0].plot(gains, clean_rmse, "o-", label="Clean RMSE (noise)")
    axs[0].plot(gains, raw_rmse, "s--", label="Raw collision RMSE")
    axs[0].axvline(gain, color="0.5", ls=":", lw=1.0, label=f"selected K_O={gain:g}")
    axs[0].set(xlabel="Observer gain K_O (1/s)", ylabel="RMSE (N m)", title="Noise vs. tracking error")
    axs[0].grid(alpha=0.25)
    axs[0].legend(fontsize=8)

    ax2 = axs[1].twinx()
    l1, = axs[1].plot(gains, delays, "o-", color="#d62728", label="Mean detection delay (ms)")
    l2, = ax2.plot(gains, recall, "s--", color="#2ca02c", label="Event detection (%)")
    axs[1].axvline(gain, color="0.5", ls=":", lw=1.0)
    axs[1].set(xlabel="Observer gain K_O (1/s)", ylabel="Delay (ms)", title="Latency vs. recall")
    ax2.set_ylabel("Event detection (%)")
    axs[1].grid(alpha=0.25)
    axs[1].legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=8, loc="center right")
    fig.savefig(out_dir / "gmo_gain_tuning.png", dpi=200)
    plt.close(fig)


def run_baseline(out_dir, gain=DEFAULT_GAIN, csv_path=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    math_check = verify_math_properties(NOMINAL)
    print(f"cek skew-symmetry M_dot-2C: {math_check['max_skew_symmetry_error']:.2e}")
    print(f"cek C^T*dq analitik vs matriks: {math_check['max_ct_dq_error']:.2e}")

    # kalo user ngasih CSV eksternal dari anggota 1, jalanin estimasi di file itu juga
    if csv_path is not None:
        ext_run = load_rollout_csv(csv_path)
        ext_est = gmo(ext_run, gain)
        csv_out = out_dir / f"{Path(csv_path).stem}_gmo.csv"
        with csv_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "r1", "r2", "score"])
            sc = residual_score(ext_est)
            for k in range(len(ext_run)):
                writer.writerow([ext_run[k, 0], ext_est[k, 0], ext_est[k, 1], sc[k]])
        print(f"hasil estimasi CSV disimpan ke {csv_out}")

    # seed dipisah sama persis kayak extended.py biar ga data leakage
    cal_runs = [simulate(8000 + i, mass_scale=(0.93, 1.0, 1.07)[i % 3], collision=False) for i in range(30)]
    dev_pairs = {
        name: [(simulate(9000 + i, collision=True, **opts), simulate(9000 + i, collision=False, **opts))
               for i in range(4)]
        for name, opts in SCENARIOS.items()
    }
    best_cfg, persist_trials = tune_persistence(gain, cal_runs, dev_pairs)
    persistence = best_cfg["persistence"]
    threshold = best_cfg["threshold"]
    print(f"tuning dev GMO (K_O={gain:g}): n={persistence}, th={threshold:.6f} N m, recall={best_cfg['dev_recall']*100:.2f}%")

    summaries = {}
    nom_test_pairs = []
    print("\nhasil uji 14 skenario (seed test 11000..11007):")
    print(f"{'skenario':22s} {'rmse':>8s} {'clean':>8s} {'raw':>8s} {'det':>7s} {'delay_ms':>9s}")
    for name, opts in SCENARIOS.items():
        rows = []
        for i in range(8):
            r = simulate(11000 + i, collision=True, **opts)
            c = simulate(11000 + i, collision=False, **opts)
            if name == "nominal":
                nom_test_pairs.append((r, c))
            rows.append(evaluate_rollout(gmo(r, gain), r, gmo(c, gain), gain, persistence, threshold))
        s = summarize_rows(rows)
        summaries[name] = s
        dstr = f"{s['delay_ms']:.2f}" if s["delay_ms"] is not None else "-"
        print(f"{name:22s} {s['rmse']['mean']:8.4f} {s['clean_rmse']['mean']:8.4f} {s['raw_rmse']['mean']:8.4f} "
              f"{s['detected']:2d}/{s['events']:<4d} {dstr:>9s}")

    sweep_res = sweep_gain(cal_runs, nom_test_pairs, persistence)
    print(f"\nsweep gain K_O (nominal, n={persistence}):")
    print(f"{'K_O':>5s} {'tau_ms':>7s} {'th':>8s} {'filt_rmse':>10s} {'raw_rmse':>9s} {'clean':>8s} {'det':>7s} {'delay_ms':>9s}")
    for x in sweep_res:
        dstr = f"{x['delay_ms']:.2f}" if x["delay_ms"] is not None else "-"
        print(f"{x['gain']:5d} {x['tau_ms']:7.2f} {x['threshold']:8.4f} {x['rmse_mean']:10.4f} "
              f"{x['raw_rmse_mean']:9.4f} {x['clean_rmse_mean']:8.4f} {x['detected']:2d}/{x['events']:<4d} {dstr:>9s}")

    sample_nom = simulate(11000, collision=True)
    sample_mass = simulate(11000, collision=True, **SCENARIOS["mass_plus15"])
    sample_heavy = simulate(11000, collision=True, **SCENARIOS["combined_heavy"])
    timing = benchmark_streaming(sample_heavy, gain)
    print(f"\ntiming streaming per step: median={timing['median_us']:.1f} us, p95={timing['p95_us']:.1f} us, "
          f"max_diff={timing['max_batch_stream_diff']:.2e}")

    save_plots(out_dir, gain, threshold, persistence, sample_nom, sample_mass, sweep_res)

    payload = {
        "gain": gain,
        "calibration_block_fpr": BLOCK_FPR,
        "math_verification": math_check,
        "selected_setting": best_cfg,
        "persistence_trials": persist_trials,
        "gain_sweep_nominal": sweep_res,
        "timing": timing,
        "scenarios": summaries,
    }
    json_path = out_dir / "gmo_baseline_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"output baseline tersimpan di {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="baseline GMO observer EL4033")
    parser.add_argument("--gain", type=float, default=DEFAULT_GAIN)
    parser.add_argument("--out", type=Path, default=Path("outputs/gmo_baseline"))
    parser.add_argument("--csv", type=Path, default=None, help="opsional: file CSV dataset dari anggota 1")
    args = parser.parse_args()
    run_baseline(args.out, gain=args.gain, csv_path=args.csv)