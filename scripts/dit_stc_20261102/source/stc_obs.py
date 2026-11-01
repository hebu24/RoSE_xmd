"""Normalize online state exactly as the preprocessed STC observations."""
import os
import h5py
import numpy as np
import torch
from ordered_obs import FlattenRGBDObservationWrapper as OrderedWrapper


class FlattenRGBDObservationWrapper(OrderedWrapper):
    def __init__(self, *args, **kwargs):
        with h5py.File(os.environ['STC_NORM_H5']) as f:
            self.state_min = f['meta/state_min'][()]
            span = f['meta/state_max'][()] - self.state_min
            self.state_scale = np.where(span > 1e-6, span, 1.0)
        super().__init__(*args, **kwargs)

    def observation(self, obs):
        out = super().observation(obs)
        state = out['state']
        if torch.is_tensor(state):
            low = torch.as_tensor(self.state_min, device=state.device, dtype=state.dtype)
            scale = torch.as_tensor(self.state_scale, device=state.device, dtype=state.dtype)
        else:
            low, scale = self.state_min, self.state_scale
        out['state'] = 2 * (state - low) / scale - 1
        return out
