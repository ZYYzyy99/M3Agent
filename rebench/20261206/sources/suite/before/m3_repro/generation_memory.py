"""Limit the legacy Omni output projection to logits consumed by generation."""
from contextlib import contextmanager


@contextmanager
def last_token_logits(lm_head):
    """Sample generation reads only the final position; preserve that projection.

    Keep every input modality, transformer hidden state and KV cache unchanged.
    Scope the hook to this generate call so training/full-sequence scoring cannot
    accidentally inherit the optimization.
    """
    import torch
    if lm_head.training or torch.is_grad_enabled():
        raise RuntimeError('Last-token projection is only valid for evaluation without gradients')
    stats = {'policy': 'last-token-output-projection-v1', 'prefill_positions': 0}

    def crop(module, args):
        hidden = args[0]
        if hidden.ndim != 3 or hidden.shape[1] < 1:
            raise ValueError('Expected batched sequence hidden states')
        stats['prefill_positions'] = max(stats['prefill_positions'], int(hidden.shape[1]))
        return (hidden[:, -1:, :],) + args[1:]

    handle = lm_head.register_forward_pre_hook(crop)
    try:
        yield stats
    finally:
        handle.remove()
