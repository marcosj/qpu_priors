"""Empirical Tanner-graph prior calibration from SI1000 syndrome shots."""

import argparse
import os
from pathlib import Path

import numpy as np
import stim

from tanner import build_tanner_graph, chunk_stats, calibrate_from_stats
from bplsd import get_decoder, decode

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
DEFAULT_CIRCUIT_PATH = Path("data/rep_d3_r1_si1000_p0.005.stim")


def load_circuit(circuit_path: str | Path) -> stim.Circuit:
    path = Path(circuit_path)
    if path.exists():
        return stim.Circuit.from_file(path)
    return stim.Circuit.generated(
        "repetition_code:memory",
        distance=3,
        rounds=1,
        after_clifford_depolarization=.005,
        after_reset_flip_probability=.01,
        before_measure_flip_probability=.025,
    )


def extract_exact_dem_priors(circuit: stim.Circuit, endpoints: list[tuple[int, int]]) -> np.ndarray:
    """Align Stim's decomposed DEM error probabilities with TannerModel.endpoints."""
    dem = circuit.detector_error_model(decompose_errors=True)
    exact_map: dict[tuple[int, int], float] = {}

    for inst in dem.flattened():
        if inst.type == "error":
            p_err = inst.args_copy()[0]
            dets = sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
            if len(dets) == 1:
                edge = (dets[0], -1)
            elif len(dets) == 2:
                edge = (dets[0], dets[1])
            else:
                continue
            prev = exact_map.get(edge, 0.0)
            exact_map[edge] = prev + p_err - 2.0 * prev * p_err

    return np.array([exact_map[ep] for ep in endpoints], dtype=np.float64)


def run_calibration(
    d: int = 3,
    r: int = 1,
    p_label: float = 0.005,
    circuit_path: str | Path = DEFAULT_CIRCUIT_PATH,
    cal_shots: int = 200_000,
    test_shots: int = 100_000,
    seed: int = 42,
    save_npz: str | None = "data/priors_d3_r1.npz",
) -> dict:
    circuit = load_circuit(circuit_path)
    model = build_tanner_graph(d=d, r=r)
    endpoints = model.endpoints
    p_stim = extract_exact_dem_priors(circuit, endpoints)

    # Sample calibration and test syndrome shots
    sampler = circuit.compile_detector_sampler(seed=seed)
    cal_dets, _ = sampler.sample(shots=cal_shots, separate_observables=True)
    test_dets, test_obs = sampler.sample(shots=test_shots, separate_observables=True)
    test_obs = test_obs.ravel()  # ensure 1D shape (test_shots,)

    # Fast prior convergence curve via chunk_stats (no extra decode calls!)
    sweep_shots = np.unique(np.geomspace(1_000, cal_shots, num=10, dtype=int))
    stats_list = []
    sweep_max_err = []
    sweep_mae = []

    prev_idx = 0
    for n_target in sweep_shots:
        chunk = cal_dets[prev_idx:n_target]
        if len(chunk) > 0:
            stats_list.append(chunk_stats(chunk, endpoints))
            prev_idx = int(n_target)
        p_sub = calibrate_from_stats(stats_list, model)
        diff = np.abs(p_sub - p_stim)
        sweep_max_err.append(float(np.max(diff)))
        sweep_mae.append(float(np.mean(diff)))

    p_cal = calibrate_from_stats(stats_list, model)

    # Decode test shots only TWICE: Stim exact vs. full-budget Calibrated
    dec_stim = get_decoder(model, p_stim)
    dec_cal = get_decoder(model, p_cal)

    errs_stim, total_test = decode(dec_stim, model, test_dets, test_obs)
    errs_cal, _ = decode(dec_cal, model, test_dets, test_obs)

    ler_stim = errs_stim / total_test
    ler_cal = errs_cal / total_test

    results = {
        "distance": d,
        "rounds": r,
        "p": p_label,
        "cal_shots": cal_shots,
        "test_shots": total_test,
        "edges": np.array([f"({u}, {v})" for u, v in endpoints], dtype=str),
        "p_stim": p_stim,
        "p_cal": p_cal,
        "errs_stim": errs_stim,
        "errs_cal": errs_cal,
        "ler_stim": ler_stim,
        "ler_cal": ler_cal,
        "sweep_shots": sweep_shots,
        "sweep_max_err": np.asarray(sweep_max_err, dtype=float),
        "sweep_mae": np.asarray(sweep_mae, dtype=float),
    }

    if save_npz:
        out_path = Path(save_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **results)

    return results


def print_summary(res: dict) -> None:
    print(f"{'Edge':<10} {'Stim exact':>12} {'Calibrated':>12} {'|Diff|':>12}")
    for edge, ps, pc in zip(res["edges"], res["p_stim"], res["p_cal"]):
        print(f"{edge:<10} {ps:12.6f} {pc:12.6f} {abs(pc - ps):12.6f}")

    max_diff = float(np.max(np.abs(res["p_cal"] - res["p_stim"])))
    n_test = int(res["test_shots"])
    print(f"\nMax abs diff: {max_diff:.6f}")
    print(f"LER (Stim exact): {res['errs_stim']}/{n_test} = {res['ler_stim']:.6f}")
    print(f"LER (Calibrated): {res['errs_cal']}/{n_test} = {res['ler_cal']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate DEM priors from SI1000 syndrome shots.")
    parser.add_argument("-c", "--circuit", default=str(DEFAULT_CIRCUIT_PATH), help="Path to .stim circuit")
    parser.add_argument("-d", "--distance", type=int, default=3)
    parser.add_argument("-r", "--rounds", type=int, default=1)
    parser.add_argument("-p", type=float, default=0.005)
    parser.add_argument("--cal-shots", type=int, default=200_000)
    parser.add_argument("--test-shots", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--out", default="data/priors_d3_r1.npz")
    args = parser.parse_args()

    res = run_calibration(
        d=args.distance,
        r=args.rounds,
        p_label=args.p,
        circuit_path=args.circuit,
        cal_shots=args.cal_shots,
        test_shots=args.test_shots,
        seed=args.seed,
        save_npz=args.out,
    )
    print_summary(res)
    if args.out:
        print(f"Saved -> {args.out}")
