"""Keep the outstanding indices of an ordinary shuffled, drop-last batch sampler."""
from collections import deque

class RecoverableBatches:
    def __init__(self, batches, total):
        self.batches = batches
        self.total = total
        self.consumed = 0
        self.pending = deque()
        self.remaining = deque()

    def __len__(self):
        return self.total - self.consumed

    def __iter__(self):
        for _ in range(len(self)):
            if not self.remaining:
                # The training dataset is indexed deterministically. RandomSampler
                # draws its permutation seed once per epoch, as in the original loop.
                self.remaining.extend(self.batches)
            batch = self.remaining.popleft()
            self.pending.append(batch)
            yield batch

    def acknowledge(self):
        self.pending.popleft()
        self.consumed += 1

    def state(self, iteration):
        assert self.consumed == iteration
        return dict(step=iteration, total=self.total, epoch_batches=len(self.batches),
                    remaining=list(self.pending) + list(self.remaining))

    def restore(self, state, iteration):
        assert state['step'] == iteration and state['total'] == self.total
        assert state['epoch_batches'] == len(self.batches)
        self.consumed = iteration
        self.remaining = deque(state['remaining'])
