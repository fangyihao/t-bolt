"""Test-only blocking collectives over temporary files; NOT a DDP backend.

This checks multi-process optimizer ownership and collective call order where
the test host prohibits network sockets. It does not validate Gloo/NCCL/HCCL.
"""
from pathlib import Path
import time
from types import SimpleNamespace

import torch


class FileCollectives:
    ReduceOp = SimpleNamespace(SUM='sum', MIN='min', MAX='max')

    def __init__(self, root, rank, world_size):
        self.root = Path(root) / 'collectives'
        self.root.mkdir(exist_ok=True)
        self.rank, self.world_size, self.sequence = rank, world_size, 0

    def is_initialized(self):
        return True

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return self.world_size

    def exchange(self, name, value):
        sequence = self.sequence
        self.sequence += 1
        path = self.root / f'{sequence}_{self.rank}.pt'
        tmp = path.with_suffix('.tmp')
        torch.save((name, value), tmp)
        tmp.replace(path)
        paths = [self.root / f'{sequence}_{rank}.pt' for rank in range(self.world_size)]
        deadline = time.monotonic() + 30
        while not all(p.exists() for p in paths):
            if time.monotonic() > deadline:
                raise TimeoutError(f'Collective {sequence} ({name}) missing a worker')
            time.sleep(.002)
        records = [torch.load(p, weights_only=False) for p in paths]
        assert all(operation == name for operation, _ in records), (sequence, records)
        return [value for _, value in records]

    def all_reduce(self, tensor, op='sum'):
        values = self.exchange('all_reduce:' + op, tensor.detach().cpu())
        stack = torch.stack(values)
        tensor.copy_(stack.sum(0) if op == 'sum' else
                     stack.amin(0) if op == 'min' else stack.amax(0))

    def broadcast(self, tensor, src):
        values = self.exchange(f'broadcast:{src}', tensor.detach().cpu() if src == self.rank else None)
        tensor.copy_(values[src])

    def broadcast_object_list(self, objects, src, device=None):
        values = self.exchange(f'broadcast_object_list:{src}', objects if src == self.rank else None)
        objects[:] = values[src]

    def all_gather_object(self, objects, value):
        objects[:] = self.exchange('all_gather_object', value)

    def barrier(self):
        self.exchange('barrier', None)

    def destroy_process_group(self):
        pass
