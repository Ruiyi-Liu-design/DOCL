"""Full-row training loader and disk-backed saved views for archived ICL."""

import gc
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader


class MergeFinalSingleton:
    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        pending = None
        for indices in self.sampler:
            if pending is None:
                pending = indices
            elif len(indices) == 1:
                pending = pending + indices
            else:
                yield pending
                pending = indices
        if pending is not None:
            yield pending

    def __len__(self):
        return len(self.sampler) - int(
            len(self.sampler) > 1 and len(self.sampler.sampler) % self.sampler.batch_size == 1
        )


def full_training_loader(dataset, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    # Preserve the loader's original sampler, including its global RNG draw order.
    loader.__dict__["batch_sampler"] = MergeFinalSingleton(loader.batch_sampler)
    return loader


class SavedView:
    def __init__(self, tensor, path, source):
        self.tensor = tensor
        self.path = path
        self.device = source.device
        self.size = tuple(source.size())
        self.stride = source.stride()
        self.offset = source.storage_offset()

    def __del__(self):
        # Release the mapped tensor before trying to unlink it on Windows.
        self.tensor = None
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            # A CPU backward view can temporarily keep the mapping alive.
            pass

    def unpack(self):
        return self.tensor.to(self.device, non_blocking=False).as_strided(self.size, self.stride, self.offset)


def fit_with_disk_views(model, training_data, scratch_dir):
    with TemporaryDirectory(prefix="icl-saved-", dir=scratch_dir) as temp:
        directory = Path(temp)
        serial = count()
        map_cpu = torch.device(model.device).type == "cpu"

        def pack(tensor):
            if tensor.device.type == "cpu" and not map_cpu:
                return tensor.detach()
            if tensor.layout != torch.strided or tensor.is_conj() or tensor.is_neg():
                raise ValueError("ICL disk offload requires a strided tensor with ordinary storage")
            length = tensor.untyped_storage().nbytes() // tensor.element_size()
            backing = tensor.detach().as_strided((length,), (1,), 0)
            path = directory / f"{next(serial):09d}.tensor"
            mapped = torch.from_file(str(path), shared=True, size=length, dtype=tensor.dtype)
            mapped.copy_(backing, non_blocking=False)
            return SavedView(mapped, path, tensor)

        def unpack(payload):
            return payload.unpack() if isinstance(payload, SavedView) else payload

        try:
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                model.fit(training_data)
        finally:
            # Collect any mapped views retained by a released training graph.
            gc.collect()
