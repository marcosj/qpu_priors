import numpy as np
import stim

from tanner import build_tanner_graph, chunk_stats, calibrate_from_stats
from bplsd import get_decoder, decode


# d=3, r=1 SI1000(p=0.005) circuit
CIRCUIT = stim.Circuit("""
R 0 1 2 3 4
X_ERROR(0.01) 0 1 2 3 4
TICK
DEPOLARIZE1(0.0005) 4
CX 0 1 2 3
DEPOLARIZE2(0.005) 0 1 2 3
TICK
DEPOLARIZE1(0.0005) 0
CX 2 1 4 3
DEPOLARIZE2(0.005) 2 1 4 3
TICK
DEPOLARIZE1(0.01) 0 2 4
X_ERROR(0.025) 1 3
MR 1 3
X_ERROR(0.01) 1 3
DETECTOR(1, 0) rec[-2]
DETECTOR(3, 0) rec[-1]
X_ERROR(0.025) 0 2 4
M 0 2 4
DETECTOR(1, 1) rec[-2] rec[-3] rec[-5]
DETECTOR(3, 1) rec[-1] rec[-2] rec[-4]
OBSERVABLE_INCLUDE(0) rec[-3]
""")

tm = build_tanner_graph(3, 1)

# Extract exact analytical probabilities from Stim DEM
dem = CIRCUIT.detector_error_model()
ep_to_idx = {ep: idx for idx, ep in enumerate(tm.endpoints)}
stim_probs = np.zeros(len(tm.endpoints), dtype=np.float64)
for inst in dem.flattened():
    if inst.type == "error":
        dets_hit = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        key = (dets_hit[0], -1) if len(dets_hit) == 1 else (min(dets_hit), max(dets_hit))
        stim_probs[ep_to_idx[key]] = inst.args_copy()[0]

# Calibrate empirically from sampled detector shots (no circuit knowledge)
sampler = CIRCUIT.compile_detector_sampler(seed=42)
cal_dets, _ = sampler.sample(200_000, separate_observables=True)
est_probs = calibrate_from_stats([chunk_stats(cal_dets.astype(np.uint8), tm.endpoints)], tm)

print(f"{'Edge':<10} {'Stim exact':>12} {'Calibrated':>12} {'|Diff|':>10}")
for ep, p_ex, p_est in zip(tm.endpoints, stim_probs, est_probs):
    print(f"{str(ep):<10} {p_ex:>12.6f} {p_est:>12.6f} {abs(p_ex - p_est):>10.6f}")
print(f"Max abs diff: {np.max(np.abs(stim_probs - est_probs)):.6f}")

# Compare decoded LER on an independent 100k-shot test set
test_dets, test_obs = sampler.sample(100_000, separate_observables=True)
test_dets = test_dets.astype(np.uint8)
test_obs = test_obs[:, 0].astype(np.uint8)

err_exact, shots = decode(get_decoder(tm, stim_probs), tm, test_dets, test_obs)
err_calib, _ = decode(get_decoder(tm, est_probs), tm, test_dets, test_obs)
print(f"LER (Stim exact): {err_exact}/{shots} = {err_exact / shots:.6f}")
print(f"LER (Calibrated): {err_calib}/{shots} = {err_calib / shots:.6f}")
