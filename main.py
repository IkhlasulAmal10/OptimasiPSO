from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font


@dataclass
class PSOConfig:
    particles: int = 30
    iterations: int = 80
    inertia: float = 0.72
    c1: float = 1.55
    c2: float = 1.55
    vmax: float = 0.25
    seed: int = 42
    speed_pieces_per_min: float = 1200.0
    setup_base_min: float = 15.0
    setup_per_color_level_min: float = 5.0
    weight_setup: float = 1.0
    weight_production: float = 1.0
    weight_makespan: float = 0.35
    mode: str = "all"  # all | machine_batch
    batch_capacity: float = 20000.0
    cap_machine_a: float = 39000.0
    cap_machine_b: float = 78000.0
    cap_machine_c: float = 61000.0
    selling_price_per_piece: float = 1500.0
    penalty_dark_change: float = 800000.0


def _find_column(df: pd.DataFrame, candidates: List[str]) -> str:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().strip()
        if key in lower_map:
            return lower_map[key]
    return ""


def load_jobs(input_path: Path, cfg: PSOConfig) -> Tuple[pd.DataFrame, Dict[str, str]]:
    df = pd.read_excel(input_path)

    required = ["No.", "Kode Pesanan", "Jumlah (pieces)", "Kode Warna"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    machine_col = _find_column(df, ["Mesin", "Machine", "Nama Mesin", "Kode Mesin", "Mesin Produksi"])
    batch_col = _find_column(df, ["Batch", "Kode Batch", "No Batch", "Lot", "Lot Batch"])

    keep_cols = required.copy()
    if machine_col:
        keep_cols.append(machine_col)
    if batch_col and batch_col not in keep_cols:
        keep_cols.append(batch_col)

    df = df[keep_cols].copy()
    df["Jumlah (pieces)"] = pd.to_numeric(df["Jumlah (pieces)"], errors="coerce")
    df["Kode Warna"] = pd.to_numeric(df["Kode Warna"], errors="coerce")

    if df["Jumlah (pieces)"].isna().any() or df["Kode Warna"].isna().any():
        raise ValueError("Ada nilai kosong/tidak valid pada Jumlah (pieces) atau Kode Warna.")

    if machine_col:
        df["Mesin"] = df[machine_col].astype(str)
    else:
        # Fallback sesuai jurnal: 3 mesin dengan kapasitas berbeda.
        machines = [
            ("Machine A", float(cfg.cap_machine_a)),
            ("Machine B", float(cfg.cap_machine_b)),
            ("Machine C", float(cfg.cap_machine_c)),
        ]
        remaining = {m: cap for m, cap in machines}
        assign = {}

        # Alokasi first-fit berdasarkan urutan job dataset.
        for idx, row in df.iterrows():
            q = float(row["Jumlah (pieces)"])
            feasible = [(m, rem) for m, rem in remaining.items() if rem >= q]
            if feasible:
                chosen = max(feasible, key=lambda x: x[1])[0]
            else:
                chosen = max(remaining.items(), key=lambda x: x[1])[0]
            assign[idx] = chosen
            remaining[chosen] -= q

        df["Mesin"] = [assign[i] for i in df.index]

    if batch_col:
        df["Batch"] = df[batch_col].astype(str)
    else:
        # Fallback batch: dibentuk dari kapasitas per mesin secara kumulatif.
        tmp = []
        for m, g in df.groupby("Mesin", sort=False):
            running = 0.0
            batch_no = 1
            for _, row in g.iterrows():
                q = float(row["Jumlah (pieces)"])
                if running + q > cfg.batch_capacity and running > 0:
                    batch_no += 1
                    running = 0.0
                running += q
                tmp.append((row.name, f"B{batch_no}"))
        map_batch = {idx: b for idx, b in tmp}
        df["Batch"] = [map_batch[i] for i in df.index]

    df["JobID"] = np.arange(1, len(df) + 1)
    df.reset_index(drop=True, inplace=True)

    source_info = {
        "machine_source": machine_col if machine_col else "fallback_3_machines_from_journal",
        "batch_source": batch_col if batch_col else "fallback_kapasitas",
    }
    return df, source_info


def setup_time(color_from: int, color_to: int, cfg: PSOConfig) -> float:
    if color_from == color_to:
        return 0.0
    return cfg.setup_base_min + cfg.setup_per_color_level_min * abs(color_to - color_from)


def add_working_minutes(current_dt: datetime, minutes: float, shift_start: int, shift_end: int) -> datetime:
    if minutes <= 0:
        return current_dt

    remaining = float(minutes)
    dt = current_dt

    while remaining > 1e-9:
        day_start = dt.replace(hour=shift_start, minute=0, second=0, microsecond=0)
        day_end = dt.replace(hour=shift_end, minute=0, second=0, microsecond=0)

        if dt < day_start:
            dt = day_start
        elif dt >= day_end:
            dt = (dt + timedelta(days=1)).replace(hour=shift_start, minute=0, second=0, microsecond=0)
            continue

        available = (day_end - dt).total_seconds() / 60.0
        use = min(available, remaining)
        dt = dt + timedelta(minutes=use)
        remaining -= use

        if remaining > 1e-9 and dt >= day_end:
            dt = (dt + timedelta(days=1)).replace(hour=shift_start, minute=0, second=0, microsecond=0)

    return dt


def build_sequences(jobs: pd.DataFrame, order_idx: np.ndarray, mode: str) -> Dict[str, pd.DataFrame]:
    ordered = jobs.loc[order_idx].copy()

    if mode == "all":
        seqs = {}
        for m, g in ordered.groupby("Mesin", sort=False):
            seqs[str(m)] = g.reset_index(drop=True)
        return seqs

    # mode machine_batch: optimasi independent per kombinasi mesin-batch
    seqs = {}
    for (m, b), g in ordered.groupby(["Mesin", "Batch"], sort=False):
        seqs[f"{m}__{b}"] = g.reset_index(drop=True)
    return seqs


def evaluate_schedule(
    jobs: pd.DataFrame,
    order_idx: np.ndarray,
    cfg: PSOConfig,
    base_datetime: datetime,
    shift_start: int,
    shift_end: int,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    seqs = build_sequences(jobs, order_idx, cfg.mode)

    total_setup = 0.0
    total_prod = 0.0
    machine_finish: Dict[str, datetime] = {}
    rows_schedule: List[Dict] = []

    for unit, seq in seqs.items():
        current = base_datetime
        prev_color = None

        for _, row in seq.iterrows():
            job_id = int(row["JobID"])
            kode_pesanan = int(row["Kode Pesanan"])
            qty = float(row["Jumlah (pieces)"])
            warna = int(row["Kode Warna"])
            mesin = str(row["Mesin"])
            batch = str(row["Batch"])

            setup_min = 0.0 if prev_color is None else setup_time(int(prev_color), warna, cfg)
            prod_min = qty / cfg.speed_pieces_per_min

            setup_start = current
            setup_end = add_working_minutes(setup_start, setup_min, shift_start, shift_end)
            prod_start = setup_end
            prod_end = add_working_minutes(prod_start, prod_min, shift_start, shift_end)

            total_setup += setup_min
            total_prod += prod_min

            rows_schedule.append(
                {
                    "Unit": unit,
                    "Mesin": mesin,
                    "Batch": batch,
                    "JobID": job_id,
                    "Kode Pesanan": kode_pesanan,
                    "Qty": qty,
                    "Warna": warna,
                    "Setup (min)": setup_min,
                    "Prod (min)": prod_min,
                    "Start Setup": setup_start,
                    "End Setup": setup_end,
                    "Start Prod": prod_start,
                    "End Prod": prod_end,
                }
            )

            current = prod_end
            prev_color = warna

        machine_finish[unit] = current

    makespan_min = 0.0
    if machine_finish:
        latest = max(machine_finish.values())
        earliest = min([base_datetime] + list(machine_finish.values()))
        makespan_min = (latest - earliest).total_seconds() / 60.0

    objective = (
        cfg.weight_setup * total_setup
        + cfg.weight_production * total_prod
        + cfg.weight_makespan * makespan_min
    )

    metrics = {
        "objective": float(objective),
        "setup_min": float(total_setup),
        "production_min": float(total_prod),
        "makespan_min": float(makespan_min),
        "total_min": float(total_setup + total_prod),
    }

    schedule_df = pd.DataFrame(rows_schedule)

    machine_rows = []
    if not schedule_df.empty:
        for unit, g in schedule_df.groupby("Unit", sort=False):
            m = str(g.iloc[0]["Mesin"])
            b = str(g.iloc[0]["Batch"])
            jobs_count = int(len(g))
            qty_sum = float(g["Qty"].sum())
            ssum = float(g["Setup (min)"].sum())
            psum = float(g["Prod (min)"].sum())
            start = pd.to_datetime(g["Start Setup"].min())
            end = pd.to_datetime(g["End Prod"].max())
            duration = (end - start).total_seconds() / 60.0
            machine_rows.append(
                {
                    "Unit": unit,
                    "Mesin": m,
                    "Batch": b,
                    "Jumlah Job": jobs_count,
                    "Total Pieces": qty_sum,
                    "Setup Total (min)": ssum,
                    "Prod Total (min)": psum,
                    "Rentang Waktu Aktual (min)": duration,
                    "Start": start,
                    "Finish": end,
                }
            )

    machine_summary = pd.DataFrame(machine_rows)
    return metrics, schedule_df, machine_summary


def decode_particle(position: np.ndarray) -> np.ndarray:
    return np.argsort(position)


def pso_optimize(
    jobs: pd.DataFrame,
    cfg: PSOConfig,
    base_datetime: datetime,
    shift_start: int,
    shift_end: int,
) -> Tuple[np.ndarray, Dict[str, float], List[Dict], List[Dict], List[Dict], pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    n_jobs = len(jobs)

    positions = rng.uniform(0, 1, size=(cfg.particles, n_jobs))
    velocities = rng.uniform(-cfg.vmax, cfg.vmax, size=(cfg.particles, n_jobs))

    pbest_positions = positions.copy()
    pbest_values = np.full(cfg.particles, np.inf, dtype=float)

    gbest_position = None
    gbest_value = float("inf")
    gbest_metrics: Dict[str, float] = {}
    gbest_order = None
    gbest_schedule = pd.DataFrame()
    gbest_machine_summary = pd.DataFrame()

    history: List[Dict] = []
    eval_rows: List[Dict] = []
    update_rows: List[Dict] = []

    for it in range(1, cfg.iterations + 1):
        costs = np.zeros(cfg.particles, dtype=float)

        for p in range(cfg.particles):
            order_idx = decode_particle(positions[p])
            metrics, _, _ = evaluate_schedule(jobs, order_idx, cfg, base_datetime, shift_start, shift_end)
            cost = metrics["objective"]
            costs[p] = cost

            seq_label = " -> ".join(jobs.loc[order_idx, "Kode Pesanan"].astype(int).astype(str).tolist())
            eval_rows.append(
                {
                    "Iteration": it,
                    "Particle": p + 1,
                    "Objective": float(cost),
                    "Setup (min)": float(metrics["setup_min"]),
                    "Production (min)": float(metrics["production_min"]),
                    "Makespan (min)": float(metrics["makespan_min"]),
                    "Sequence": seq_label,
                }
            )

            if cost < pbest_values[p]:
                pbest_values[p] = cost
                pbest_positions[p] = positions[p].copy()

            if cost < gbest_value:
                gbest_value = cost
                gbest_position = positions[p].copy()
                gbest_metrics = metrics.copy()
                gbest_order = order_idx.copy()
                _, gbest_schedule, gbest_machine_summary = evaluate_schedule(
                    jobs, gbest_order, cfg, base_datetime, shift_start, shift_end
                )

        if gbest_position is None:
            raise RuntimeError("Global best tidak ditemukan.")

        history.append(
            {
                "iteration": it,
                "gbest_objective": float(gbest_value),
                "gbest_setup_min": float(gbest_metrics["setup_min"]),
                "gbest_production_min": float(gbest_metrics["production_min"]),
                "gbest_makespan_min": float(gbest_metrics["makespan_min"]),
                "mean_objective": float(np.mean(costs)),
                "std_objective": float(np.std(costs)),
                "worst_objective": float(np.max(costs)),
            }
        )

        r1 = rng.random((cfg.particles, n_jobs))
        r2 = rng.random((cfg.particles, n_jobs))

        v_old = velocities.copy()
        x_old = positions.copy()

        inertia_term = cfg.inertia * v_old
        cognitive_term = cfg.c1 * r1 * (pbest_positions - x_old)
        social_term = cfg.c2 * r2 * (gbest_position - x_old)

        velocities = inertia_term + cognitive_term + social_term
        velocities = np.clip(velocities, -cfg.vmax, cfg.vmax)
        positions = x_old + velocities

        # Tabel manual update per dimensi (detail iterasi)
        for p in range(cfg.particles):
            for d in range(n_jobs):
                update_rows.append(
                    {
                        "Iteration": it,
                        "Particle": p + 1,
                        "Dim": d + 1,
                        "x_old": float(x_old[p, d]),
                        "v_old": float(v_old[p, d]),
                        "pbest": float(pbest_positions[p, d]),
                        "gbest": float(gbest_position[d]),
                        "r1": float(r1[p, d]),
                        "r2": float(r2[p, d]),
                        "inertia": float(inertia_term[p, d]),
                        "cognitive": float(cognitive_term[p, d]),
                        "social": float(social_term[p, d]),
                        "v_new": float(velocities[p, d]),
                        "x_new": float(positions[p, d]),
                        "Formula_v": "v(t+1)=w*v(t)+c1*r1*(pbest-x)+c2*r2*(gbest-x)",
                        "Formula_x": "x(t+1)=x(t)+v(t+1)",
                    }
                )

    if gbest_order is None:
        raise RuntimeError("PSO gagal menghasilkan urutan terbaik.")

    return (
        gbest_order,
        gbest_metrics,
        history,
        eval_rows,
        update_rows,
        gbest_schedule,
        gbest_machine_summary,
    )


def pso_optimize_light(
    jobs: pd.DataFrame,
    cfg: PSOConfig,
    base_datetime: datetime,
    shift_start: int,
    shift_end: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(cfg.seed)
    n_jobs = len(jobs)

    positions = rng.uniform(0, 1, size=(cfg.particles, n_jobs))
    velocities = rng.uniform(-cfg.vmax, cfg.vmax, size=(cfg.particles, n_jobs))
    pbest_positions = positions.copy()
    pbest_values = np.full(cfg.particles, np.inf, dtype=float)

    gbest_position = None
    gbest_value = float("inf")
    gbest_order = None
    gbest_metrics: Dict[str, float] = {}

    for _ in range(cfg.iterations):
        for p in range(cfg.particles):
            order_idx = decode_particle(positions[p])
            metrics, _, _ = evaluate_schedule(jobs, order_idx, cfg, base_datetime, shift_start, shift_end)
            cost = metrics["objective"]

            if cost < pbest_values[p]:
                pbest_values[p] = cost
                pbest_positions[p] = positions[p].copy()

            if cost < gbest_value:
                gbest_value = cost
                gbest_position = positions[p].copy()
                gbest_order = order_idx.copy()
                gbest_metrics = metrics.copy()

        if gbest_position is None:
            raise RuntimeError("Global best tidak ditemukan pada PSO light.")

        r1 = rng.random((cfg.particles, n_jobs))
        r2 = rng.random((cfg.particles, n_jobs))
        velocities = (
            cfg.inertia * velocities
            + cfg.c1 * r1 * (pbest_positions - positions)
            + cfg.c2 * r2 * (gbest_position - positions)
        )
        velocities = np.clip(velocities, -cfg.vmax, cfg.vmax)
        positions = positions + velocities

    if gbest_order is None:
        raise RuntimeError("PSO light gagal menghasilkan urutan terbaik.")
    return gbest_order, gbest_metrics


def get_journal_sequences() -> Dict[int, Dict[str, List[int]]]:
    # Diambil dari tabel hasil eksperimen pada jurnal (Table III, IV, V).
    return {
        1: {
            "Machine A": [15, 2, 3, 9],
            "Machine B": [12, 1, 7, 10, 4, 11, 13],
            "Machine C": [8, 6, 5, 14],
        },
        2: {
            "Machine A": [15, 3, 2, 9],
            "Machine B": [7, 8, 11, 14, 13, 4, 10],
            "Machine C": [6, 12, 1, 5],
        },
        3: {
            "Machine A": [15, 9, 13, 2],
            "Machine B": [6, 7, 3, 11, 5, 10, 4],
            "Machine C": [8, 1, 12, 14],
        },
    }


def _machine_sequences_from_order(jobs: pd.DataFrame, order_idx: np.ndarray) -> Dict[str, List[int]]:
    ordered = jobs.loc[order_idx].copy()
    seqs: Dict[str, List[int]] = {}
    for m, g in ordered.groupby("Mesin", sort=False):
        seqs[str(m)] = g["No."].astype(int).tolist()
    return seqs


def evaluate_journal_metrics_for_sequences(
    jobs: pd.DataFrame,
    machine_sequences: Dict[str, List[int]],
    cfg: PSOConfig,
    base_datetime: datetime,
    shift_start: int,
    shift_end: int,
) -> Dict[str, float]:
    by_no = jobs.set_index("No.")

    darker_changes = 0
    setup_min = 0.0
    total_pieces = 0.0
    machine_finish: Dict[str, datetime] = {}

    for machine, seq in machine_sequences.items():
        current = base_datetime
        prev_color = None
        for no in seq:
            if no not in by_no.index:
                continue
            row = by_no.loc[no]
            qty = float(row["Jumlah (pieces)"])
            color = int(row["Kode Warna"])
            total_pieces += qty

            setup = 0.0
            if prev_color is not None:
                setup = setup_time(prev_color, color, cfg)
                if color > prev_color:
                    darker_changes += 1
            prod = qty / cfg.speed_pieces_per_min
            setup_min += setup

            setup_end = add_working_minutes(current, setup, shift_start, shift_end)
            prod_end = add_working_minutes(setup_end, prod, shift_start, shift_end)
            current = prod_end
            prev_color = color

        machine_finish[machine] = current

    production_min = total_pieces / cfg.speed_pieces_per_min
    makespan_min = 0.0
    if machine_finish:
        latest = max(machine_finish.values())
        earliest = min([base_datetime] + list(machine_finish.values()))
        makespan_min = (latest - earliest).total_seconds() / 60.0

    gross_revenue = total_pieces * cfg.selling_price_per_piece
    total_penalty = darker_changes * cfg.penalty_dark_change
    net_profit = gross_revenue - total_penalty

    return {
        "Total Pieces": total_pieces,
        "Gross Revenue": gross_revenue,
        "Darker Changes": float(darker_changes),
        "Penalty (IDR)": total_penalty,
        "Net Profit (IDR)": net_profit,
        "Setup (min)": setup_min,
        "Production (min)": production_min,
        "Makespan (min)": makespan_min,
    }


def build_journal_comparison(
    jobs: pd.DataFrame,
    cfg: PSOConfig,
    base_datetime: datetime,
    shift_start: int,
    shift_end: int,
) -> pd.DataFrame:
    journal_sequences = get_journal_sequences()
    journal_compute_time = {1: 28.3, 2: 48.7, 3: 127.7}
    exp_configs = {1: (10, 50), 2: (50, 50), 3: (100, 100)}

    rows: List[Dict] = []
    journal_profit_by_exp: Dict[int, float] = {}

    # Baris hasil jurnal (PO) sesuai angka yang tersedia di paper.
    for exp_id in [1, 2, 3]:
        seq = journal_sequences[exp_id]
        met = evaluate_journal_metrics_for_sequences(jobs, seq, cfg, base_datetime, shift_start, shift_end)
        journal_profit_by_exp[exp_id] = float(met["Net Profit (IDR)"])
        pop, it = exp_configs[exp_id]
        rows.append(
            {
                "Experiment": exp_id,
                "Method": "PO (Jurnal)",
                "Population": pop,
                "Iterations": it,
                "Runtime (sec)": journal_compute_time[exp_id],
                **met,
                "Source": "Table III/IV/V + Table VI",
            }
        )

    # Baris hasil PSO dengan konfigurasi eksperimen yang sama.
    for exp_id in [1, 2, 3]:
        pop, it = exp_configs[exp_id]
        cfg_run = replace(cfg, particles=pop, iterations=it, mode="all")
        t0 = time.perf_counter()
        best_order, _ = pso_optimize_light(jobs, cfg_run, base_datetime, shift_start, shift_end)
        elapsed = time.perf_counter() - t0
        pso_seq = _machine_sequences_from_order(jobs, best_order)
        met = evaluate_journal_metrics_for_sequences(jobs, pso_seq, cfg_run, base_datetime, shift_start, shift_end)
        rows.append(
            {
                "Experiment": exp_id,
                "Method": "PSO (Model Ini)",
                "Population": pop,
                "Iterations": it,
                "Runtime (sec)": elapsed,
                **met,
                "Source": "Hasil eksekusi ulang",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["Delta Profit vs Jurnal (IDR)"] = 0.0
    df["Delta Runtime vs Jurnal (sec)"] = 0.0
    for i, row in df.iterrows():
        exp_id = int(row["Experiment"])
        if row["Method"] == "PSO (Model Ini)":
            base_profit = journal_profit_by_exp.get(exp_id, 0.0)
            base_runtime = journal_compute_time.get(exp_id, 0.0)
            df.at[i, "Delta Profit vs Jurnal (IDR)"] = float(row["Net Profit (IDR)"] - base_profit)
            df.at[i, "Delta Runtime vs Jurnal (sec)"] = float(row["Runtime (sec)"] - base_runtime)
        else:
            df.at[i, "Delta Profit vs Jurnal (IDR)"] = 0.0
            df.at[i, "Delta Runtime vs Jurnal (sec)"] = 0.0

    return df


def build_machine_comparison(
    baseline_machine: pd.DataFrame,
    optimized_machine: pd.DataFrame,
) -> pd.DataFrame:
    if baseline_machine.empty and optimized_machine.empty:
        return pd.DataFrame()

    left = baseline_machine.copy()
    right = optimized_machine.copy()

    left_cols = {
        "Setup Total (min)": "Baseline Setup (min)",
        "Prod Total (min)": "Baseline Prod (min)",
        "Rentang Waktu Aktual (min)": "Baseline Span (min)",
        "Jumlah Job": "Jumlah Job",
        "Total Pieces": "Total Pieces",
    }
    right_cols = {
        "Setup Total (min)": "PSO Setup (min)",
        "Prod Total (min)": "PSO Prod (min)",
        "Rentang Waktu Aktual (min)": "PSO Span (min)",
    }

    left = left.rename(columns=left_cols)
    right = right.rename(columns=right_cols)

    cols_left = ["Unit", "Mesin", "Batch", "Jumlah Job", "Total Pieces", "Baseline Setup (min)", "Baseline Prod (min)", "Baseline Span (min)"]
    cols_right = ["Unit", "PSO Setup (min)", "PSO Prod (min)", "PSO Span (min)"]

    merged = left[cols_left].merge(right[cols_right], on="Unit", how="outer")

    merged["Baseline Objective Unit"] = merged["Baseline Setup (min)"].fillna(0) + merged["Baseline Prod (min)"].fillna(0)
    merged["PSO Objective Unit"] = merged["PSO Setup (min)"].fillna(0) + merged["PSO Prod (min)"].fillna(0)
    merged["Improvement Unit (%)"] = np.where(
        merged["Baseline Objective Unit"] == 0,
        0.0,
        (merged["Baseline Objective Unit"] - merged["PSO Objective Unit"]) / merged["Baseline Objective Unit"] * 100.0,
    )
    return merged


def write_excel_report(
    output_path: Path,
    jobs: pd.DataFrame,
    source_info: Dict[str, str],
    cfg: PSOConfig,
    history: List[Dict],
    eval_rows: List[Dict],
    update_rows: List[Dict],
    baseline_metrics: Dict[str, float],
    optimized_metrics: Dict[str, float],
    schedule_df: pd.DataFrame,
    machine_compare: pd.DataFrame,
    journal_compare: pd.DataFrame,
) -> None:
    wb = Workbook()

    ws_param = wb.active
    ws_param.title = "Parameters"
    ws_param.append(["Parameter", "Value"])
    ws_param["A1"].font = ws_param["B1"].font = Font(bold=True)

    params = [
        ("Input File", "Data Produksi.xlsx"),
        ("Mode Optimasi", cfg.mode),
        ("Machine Source", source_info["machine_source"]),
        ("Batch Source", source_info["batch_source"]),
        ("Batch Capacity", cfg.batch_capacity),
        ("Machine A Capacity (pieces)", cfg.cap_machine_a),
        ("Machine B Capacity (pieces)", cfg.cap_machine_b),
        ("Machine C Capacity (pieces)", cfg.cap_machine_c),
        ("Particles", cfg.particles),
        ("Iterations", cfg.iterations),
        ("w (inertia)", cfg.inertia),
        ("c1", cfg.c1),
        ("c2", cfg.c2),
        ("vmax", cfg.vmax),
        ("Speed (pieces/min)", cfg.speed_pieces_per_min),
        ("Setup base (min)", cfg.setup_base_min),
        ("Setup per level (min)", cfg.setup_per_color_level_min),
        ("Weight Setup", cfg.weight_setup),
        ("Weight Production", cfg.weight_production),
        ("Weight Makespan", cfg.weight_makespan),
        ("Selling Price per Piece (IDR)", cfg.selling_price_per_piece),
        ("Penalty Dark Change (IDR)", cfg.penalty_dark_change),
        ("Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]

    for r, (k, v) in enumerate(params, start=2):
        ws_param.cell(r, 1, k)
        ws_param.cell(r, 2, v)

    ws_jobs = wb.create_sheet("JobsData")
    jobs_cols = ["JobID", "No.", "Kode Pesanan", "Jumlah (pieces)", "Kode Warna", "Mesin", "Batch"]
    ws_jobs.append(jobs_cols)
    for c in range(1, len(jobs_cols) + 1):
        ws_jobs.cell(1, c).font = Font(bold=True)
    for _, row in jobs.iterrows():
        ws_jobs.append([row[c] for c in jobs_cols])

    ws_sum = wb.create_sheet("Summary")
    ws_sum.append(["Metric", "Value"])
    ws_sum["A1"].font = ws_sum["B1"].font = Font(bold=True)
    ws_sum.append(["Baseline Objective", baseline_metrics["objective"]])
    ws_sum.append(["Baseline Setup (min)", baseline_metrics["setup_min"]])
    ws_sum.append(["Baseline Production (min)", baseline_metrics["production_min"]])
    ws_sum.append(["Baseline Makespan (min)", baseline_metrics["makespan_min"]])
    ws_sum.append(["PSO Objective", optimized_metrics["objective"]])
    ws_sum.append(["PSO Setup (min)", optimized_metrics["setup_min"]])
    ws_sum.append(["PSO Production (min)", optimized_metrics["production_min"]])
    ws_sum.append(["PSO Makespan (min)", optimized_metrics["makespan_min"]])
    ws_sum.append(["Improvement Objective (%)", "=IF(B2=0,0,(B2-B6)/B2)"])

    ws_iter = wb.create_sheet("Iterations")
    iter_cols = [
        "iteration",
        "gbest_objective",
        "gbest_setup_min",
        "gbest_production_min",
        "gbest_makespan_min",
        "mean_objective",
        "std_objective",
        "worst_objective",
    ]
    ws_iter.append(iter_cols + ["improvement_vs_prev"])
    for c in range(1, len(iter_cols) + 2):
        ws_iter.cell(1, c).font = Font(bold=True)

    for i, h in enumerate(history, start=2):
        ws_iter.append([h[k] for k in iter_cols] + [None])
        if i == 2:
            ws_iter.cell(i, len(iter_cols) + 1, 0.0)
        else:
            ws_iter.cell(i, len(iter_cols) + 1, f"=IF(B{i-1}=0,0,(B{i-1}-B{i})/B{i-1})")

    ws_eval = wb.create_sheet("ParticleEvaluation")
    eval_df = pd.DataFrame(eval_rows)
    if eval_df.empty:
        ws_eval.append(["No Data"])
    else:
        ws_eval.append(list(eval_df.columns))
        for c in range(1, len(eval_df.columns) + 1):
            ws_eval.cell(1, c).font = Font(bold=True)
        for _, row in eval_df.iterrows():
            ws_eval.append(row.tolist())

    ws_update = wb.create_sheet("PSO_Update_Steps")
    update_df = pd.DataFrame(update_rows)
    if update_df.empty:
        ws_update.append(["No Data"])
    else:
        ws_update.append(list(update_df.columns))
        for c in range(1, len(update_df.columns) + 1):
            ws_update.cell(1, c).font = Font(bold=True)
        for _, row in update_df.iterrows():
            ws_update.append(row.tolist())

    ws_manual = wb.create_sheet("ManualFormula")
    ws_manual.append(["Step", "Rumus", "Keterangan"])
    ws_manual["A1"].font = ws_manual["B1"].font = ws_manual["C1"].font = Font(bold=True)
    manual_rows = [
        (
            "1. Produksi per job",
            "t_prod_i = Qty_i / Speed",
            "Waktu proses job i (menit)",
        ),
        (
            "2. Setup antar job",
            "t_setup_i = 0 (warna sama), else setup_base + setup_per_level*|warna_i - warna_(i-1)|",
            "Tambahan downtime setup",
        ),
        (
            "3. Batas jam kerja",
            "t_end = add_working_minutes(t_start, durasi, shift_start, shift_end)",
            "Jika melewati shift_end, dilanjut hari kerja berikutnya",
        ),
        (
            "4. Posisi -> urutan job",
            "sequence = argsort(x)",
            "Random-key encoding PSO",
        ),
        (
            "5. Velocity update",
            "v(t+1)=w*v(t)+c1*r1*(pbest-x)+c2*r2*(gbest-x)",
            "Update kecepatan partikel",
        ),
        (
            "6. Position update",
            "x(t+1)=x(t)+v(t+1)",
            "Update posisi partikel",
        ),
        (
            "7. Objective",
            "f = w_setup*Sum(setup)+w_prod*Sum(prod)+w_makespan*makespan",
            "Nilai minimum = solusi terbaik",
        ),
    ]
    for row in manual_rows:
        ws_manual.append(list(row))

    ws_sched = wb.create_sheet("ScheduleDetail")
    if schedule_df.empty:
        ws_sched.append(["No Data"])
    else:
        sched_cols = list(schedule_df.columns)
        ws_sched.append(sched_cols)
        for c in range(1, len(sched_cols) + 1):
            ws_sched.cell(1, c).font = Font(bold=True)
        for _, row in schedule_df.iterrows():
            ws_sched.append(row.tolist())

    ws_machine = wb.create_sheet("MachineSummary")
    if machine_compare.empty:
        ws_machine.append(["No Data"])
    else:
        mcols = list(machine_compare.columns)
        ws_machine.append(mcols)
        for c in range(1, len(mcols) + 1):
            ws_machine.cell(1, c).font = Font(bold=True)
        for _, row in machine_compare.iterrows():
            ws_machine.append(row.tolist())

    ws_journal = wb.create_sheet("JournalComparison")
    if journal_compare.empty:
        ws_journal.append(["No Data"])
    else:
        jcols = list(journal_compare.columns)
        ws_journal.append(jcols)
        for c in range(1, len(jcols) + 1):
            ws_journal.cell(1, c).font = Font(bold=True)
        for _, row in journal_compare.iterrows():
            ws_journal.append(row.tolist())

    wb.save(output_path)


def print_terminal_report(
    cfg: PSOConfig,
    baseline_metrics: Dict[str, float],
    optimized_metrics: Dict[str, float],
    history: List[Dict],
    machine_compare: pd.DataFrame,
    journal_compare: pd.DataFrame,
) -> None:
    print("\n=== REPRESENTASI SOLUSI PSO + JOB SCHEDULING DENGAN BATAS JAM KERJA ===")
    print(f"Mode optimasi                : {cfg.mode}")
    print(f"Objective baseline           : {baseline_metrics['objective']:.4f}")
    print(f"Objective terbaik (PSO)      : {optimized_metrics['objective']:.4f}")

    imp = 0.0
    if baseline_metrics["objective"] != 0:
        imp = (baseline_metrics["objective"] - optimized_metrics["objective"]) / baseline_metrics["objective"] * 100.0

    print(f"Improvement objective (%)    : {imp:.2f}%")
    print(
        f"Setup (baseline -> PSO)      : {baseline_metrics['setup_min']:.2f} -> {optimized_metrics['setup_min']:.2f} min"
    )
    print(
        f"Production (baseline -> PSO) : {baseline_metrics['production_min']:.2f} -> {optimized_metrics['production_min']:.2f} min"
    )
    print(
        f"Makespan (baseline -> PSO)   : {baseline_metrics['makespan_min']:.2f} -> {optimized_metrics['makespan_min']:.2f} min"
    )

    print("\nRingkasan per mesin/batch:")
    if machine_compare.empty:
        print("- Tidak ada data unit mesin/batch.")
    else:
        view_cols = [
            "Unit",
            "Mesin",
            "Batch",
            "Jumlah Job",
            "Total Pieces",
            "Baseline Setup (min)",
            "PSO Setup (min)",
            "Baseline Objective Unit",
            "PSO Objective Unit",
            "Improvement Unit (%)",
        ]
        print(machine_compare[view_cols].to_string(index=False))

    print("\nLog iterasi (ringkas):")
    for h in history:
        print(
            f"Iter {h['iteration']:03d} | Gbest={h['gbest_objective']:.4f} | "
            f"Setup={h['gbest_setup_min']:.2f} | Prod={h['gbest_production_min']:.2f} | "
            f"Makespan={h['gbest_makespan_min']:.2f}"
        )

    print("\nKomparasi detail PSO vs hasil jurnal:")
    if journal_compare.empty:
        print("- Data komparasi jurnal tidak tersedia.")
    else:
        view_cols = [
            "Experiment",
            "Method",
            "Population",
            "Iterations",
            "Runtime (sec)",
            "Gross Revenue",
            "Darker Changes",
            "Penalty (IDR)",
            "Net Profit (IDR)",
            "Delta Profit vs Jurnal (IDR)",
            "Delta Runtime vs Jurnal (sec)",
        ]
        print(journal_compare[view_cols].to_string(index=False))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PSO Job Selection + Job Scheduling dengan jam kerja mesin")
    p.add_argument("--input", type=str, default="Data Produksi.xlsx")
    p.add_argument("--output", type=str, default="")
    p.add_argument("--mode", type=str, choices=["all", "machine_batch"], default="all")
    p.add_argument("--particles", type=int, default=30)
    p.add_argument("--iterations", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--speed", type=float, default=1200.0)
    p.add_argument("--setup-base", type=float, default=15.0)
    p.add_argument("--setup-per-level", type=float, default=5.0)
    p.add_argument("--weight-setup", type=float, default=1.0)
    p.add_argument("--weight-production", type=float, default=1.0)
    p.add_argument("--weight-makespan", type=float, default=0.35)
    p.add_argument("--batch-capacity", type=float, default=20000.0)
    p.add_argument("--cap-machine-a", type=float, default=39000.0)
    p.add_argument("--cap-machine-b", type=float, default=78000.0)
    p.add_argument("--cap-machine-c", type=float, default=61000.0)
    p.add_argument("--selling-price", type=float, default=1500.0)
    p.add_argument("--penalty-dark", type=float, default=800000.0)
    p.add_argument("--start-datetime", type=str, default="2026-04-15 08:00")
    p.add_argument("--shift-start", type=int, default=8)
    p.add_argument("--shift-end", type=int, default=17)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = PSOConfig(
        particles=args.particles,
        iterations=args.iterations,
        seed=args.seed,
        speed_pieces_per_min=args.speed,
        setup_base_min=args.setup_base,
        setup_per_color_level_min=args.setup_per_level,
        weight_setup=args.weight_setup,
        weight_production=args.weight_production,
        weight_makespan=args.weight_makespan,
        mode=args.mode,
        batch_capacity=args.batch_capacity,
        cap_machine_a=args.cap_machine_a,
        cap_machine_b=args.cap_machine_b,
        cap_machine_c=args.cap_machine_c,
        selling_price_per_piece=args.selling_price,
        penalty_dark_change=args.penalty_dark,
    )

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {input_path}")

    base_dt = datetime.strptime(args.start_datetime, "%Y-%m-%d %H:%M")

    jobs, source_info = load_jobs(input_path, cfg)

    baseline_order = np.arange(len(jobs))
    baseline_metrics, _, baseline_machine = evaluate_schedule(
        jobs, baseline_order, cfg, base_dt, args.shift_start, args.shift_end
    )

    (
        best_order,
        best_metrics,
        history,
        eval_rows,
        update_rows,
        best_schedule,
        best_machine,
    ) = pso_optimize(jobs, cfg, base_dt, args.shift_start, args.shift_end)

    _ = best_order

    machine_compare = build_machine_comparison(baseline_machine, best_machine)
    journal_compare = build_journal_comparison(jobs, cfg, base_dt, args.shift_start, args.shift_end)

    out = Path(args.output) if args.output.strip() else Path(f"Hasil_Analisis_PSO_Scheduling_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")

    write_excel_report(
        output_path=out,
        jobs=jobs,
        source_info=source_info,
        cfg=cfg,
        history=history,
        eval_rows=eval_rows,
        update_rows=update_rows,
        baseline_metrics=baseline_metrics,
        optimized_metrics=best_metrics,
        schedule_df=best_schedule,
        machine_compare=machine_compare,
        journal_compare=journal_compare,
    )

    print_terminal_report(cfg, baseline_metrics, best_metrics, history, machine_compare, journal_compare)
    print(f"\nFile hasil tersimpan: {out.resolve()}")


if __name__ == "__main__":
    main()
