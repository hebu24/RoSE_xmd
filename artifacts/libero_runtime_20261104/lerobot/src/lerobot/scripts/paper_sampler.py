"""Record the native shuffled epoch and the number of frames the trainer consumed."""
import hashlib
import random
import numpy as np
import torch

class PaperSampler:
    def __init__(self, native, source):
        self.native = native
        self.source = str(source)
        self.index_sha = hashlib.sha256(np.asarray(native.indices, dtype='<i8').tobytes()).hexdigest()
        self.order = []
        self.used = 0
        self.restoring = False

    def __len__(self):
        return len(self.native)

    def __iter__(self):
        if not self.restoring:
            assert self.used == len(self.order)
            self.order = list(self.native)
            self.used = 0
        self.restoring = False
        yield from self.order[self.used:]

    def acknowledge(self, count):
        self.used += count
        assert 0 < self.used <= len(self.order)

    def save(self, directory, step):
        assert len(self.order) == len(self.native)
        state = dict(step=step, source=self.source, index_sha=self.index_sha, used=self.used,
                     order=torch.tensor(self.order), python=random.getstate(), numpy=np.random.get_state())
        dest = directory/'training_state/paper_sampler.pt'
        tmp = dest.with_suffix('.next')
        torch.save(state, tmp)
        tmp.replace(dest)

    def restore(self, directory, step, *, new_stage=False):
        s = torch.load(directory/'training_state/paper_sampler.pt', map_location='cpu', weights_only=False)
        assert s['step'] == step
        random.setstate(s['python'])
        np.random.set_state(s['numpy'])
        if new_stage:
            assert step == 90000 and s['source'] != self.source
            return
        assert s['source'] == self.source and s['index_sha'] == self.index_sha
        self.order = s['order'].tolist()
        self.used = s['used']
        assert sorted(self.order) == sorted(self.native.indices) and 0 < self.used <= len(self.order)
        self.restoring = self.used < len(self.order)
