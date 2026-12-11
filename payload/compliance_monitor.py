"""Runtime checks for one DAPI / one marker / one forward, never inference TTA."""
from collections import Counter
import random
import numpy as np
import torch

MARKERS = ("CD68", "CD45RO", "HLA-DR", "Vimentin")


class ComplianceMonitor:
    def __init__(self, model, spatial_shape=(256, 256)):
        self.model = model
        self.spatial_shape = tuple(spatial_shape)
        self.calls = 0
        self.by_marker = Counter()
        self.decode_counts = Counter()
        self.current_target = None
        self.current_decodes = 0
        self.closed = False
        self.original_decode = model._decode_task

        def decode(*args, **kwargs):
            target = kwargs.get("task", args[2] if len(args) > 2 else None)
            assert target == self.current_target, "unexpected marker decode"
            self.current_decodes += 1
            assert self.current_decodes == 1, "more than one target decode in a forward"
            self.decode_counts[target] += 1
            return self.original_decode(*args, **kwargs)

        model._decode_task = decode
        self.pre_handle = model.register_forward_pre_hook(self._before, with_kwargs=True)
        self.post_handle = model.register_forward_hook(self._after, with_kwargs=True)

    def _before(self, module, args, kwargs):
        assert len(args) == 1 and isinstance(args[0], torch.Tensor), "only one DAPI tensor input"
        assert set(kwargs).issubset({"task_name"}), "forbidden model keyword input"
        target = kwargs.get("task_name")
        assert isinstance(target, str) and target in MARKERS, "exactly one marker must be specified"
        x = args[0]
        assert x.ndim == 4 and x.shape[0] == 1, "inference batch must be 1"
        assert tuple(x.shape[-2:]) == self.spatial_shape, "original input spatial shape required"
        assert not any(m.training for m in module.modules()), "model must remain in eval mode"
        self.current_target = target
        self.current_decodes = 0
        random.seed(2026)
        np.random.seed(2026)
        torch.manual_seed(2026)

    def _after(self, module, args, kwargs, output):
        predictions = getattr(output, "predictions", None)
        if predictions is None and isinstance(output, dict):
            predictions = output.get("predictions", output)
        assert isinstance(predictions, dict) and set(predictions) == {self.current_target}, "one target output required"
        assert self.current_decodes == 1, "one target decoder execution required"
        y = predictions[self.current_target]
        assert y.ndim == 4 and y.shape[0] == 1, "output batch must be 1"
        assert tuple(y.shape[-2:]) == self.spatial_shape, "output must preserve coordinates and shape"
        self.calls += 1
        self.by_marker[self.current_target] += 1

    def report(self):
        return {"model_forwards": self.calls, "forwards_by_marker": dict(self.by_marker),
                "decoder_calls_by_marker": dict(self.decode_counts),
                "batch_size": 1, "tta": "none", "seed_per_sample_marker": 2026,
                "extra_model_inputs": [], "one_decoder_per_forward": True}

    def close(self):
        if not self.closed:
            self.pre_handle.remove()
            self.post_handle.remove()
            self.model._decode_task = self.original_decode
            self.closed = True
