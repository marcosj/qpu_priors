from typing import Any

import numpy as np
from ldpc import BpLsdDecoder
from tanner import TannerModel

DECODER_NAME = "BpLsdDecoder"
DECODER_SETTINGS = {
    "max_iterations": 30,
    "check_update": "MinSum",
    "min_sum_normalization": 1,
    "schedule": "SerialHorizontalCheckwise",
    "lsd_order": 0,
    "lsd_method": "LSD_0",
}


def get_decoder(model: TannerModel, base_probs: np.ndarray) -> Any:
    return BpLsdDecoder(model.H, channel_probs=base_probs, **DECODER_SETTINGS)


def decode(
    decod: Any,
    model: TannerModel,
    dets: np.ndarray,
    observables: np.ndarray,
) -> tuple[int, int]:
    """Decode detector shots with BP(minsum)+LSD and return `(errors, shots)`."""
    shots = len(dets)
    e_hat = decod.batch_decode(dets)
    preds = (e_hat @ model.obs_vec) & 1
    errors = int(np.sum(preds != observables))
    obs = np.asarray(observables).ravel()
    errors = int(np.sum(preds != obs))
    return errors, shots
