import numpy as np
from ldpc import BpLsdDecoder

DECODER_NAME = "BpLsdDecoder"
DECODER_SETTINGS = {
    "max_iter": 30,
    "bp_method": "minimum_sum",
    "ms_scaling_factor": 0.625,
    "schedule": "serial",
    "random_schedule_seed": 0,
    "lsd_order": 0,
    "lsd_method": "LSD_0",
}


def get_decoder(model: TannerModel, base_probs: np.ndarray) -> BpLsdDecoder:
    return BpLsdDecoder(model.H, error_channel=base_probs, **DECODER_SETTINGS)


def decode(
    bplsd: BpLsdDecoder,
    model: TannerModel,
    dets: np.ndarray,
    observables: np.ndarray,
) -> tuple[int, int]:
    """Decode detector shots with BP(minsum)+LSD and return `(errors, shots)`."""
    shots = len(dets)
    preds = np.empty(shots, dtype=np.uint8)
    for idx in range(shots):
        e_hat = bplsd.decode(dets[idx])
        preds[idx] = int((e_hat @ model.obs_vec) & 1)

    observables = np.asarray(observables).ravel()
    errors = int(np.sum(preds != observables))
    return errors, shots
