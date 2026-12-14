# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Keep runtime metadata on ctx, and let autograd own saved tensors.'

import torch


class _TensorSlot:
    __slots__ = ("index",)

    def __init__(self, index):
        self.index = index


def _pack(value, tensors, slots):
    if isinstance(value, torch.Tensor):
        key = id(value)
        if key not in slots:
            slots[key] = _TensorSlot(len(tensors))
            tensors.append(value)
        return slots[key]
    if isinstance(value, dict):
        return {key: _pack(child, tensors, slots) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_pack(child, tensors, slots) for child in value)
    if isinstance(value, list):
        return [_pack(child, tensors, slots) for child in value]
    return value


def pack_saved_tensors(value):
    'Return a tensor-free tree and the tensors to pass to save_for_backward.'
    tensors = []
    slots = {}
    tree = _pack(value, tensors, slots)
    return tree, tensors


def unpack_saved_tensors(tree, tensors):
    """Rebuild a private contract from one read of ctx.saved_tensors."""
    if isinstance(tree, _TensorSlot):
        return tensors[tree.index]
    if isinstance(tree, dict):
        return {key: unpack_saved_tensors(value, tensors) for key, value in tree.items()}
    if isinstance(tree, tuple):
        return tuple(unpack_saved_tensors(value, tensors) for value in tree)
    if isinstance(tree, list):
        return [unpack_saved_tensors(value, tensors) for value in tree]
    return tree
