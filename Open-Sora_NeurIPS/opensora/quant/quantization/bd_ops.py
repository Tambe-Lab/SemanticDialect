import os
import torch
import numpy as np

FP16_EXPONENT_BIAS = 15
FP16_MIN_NORMAL = 2 ** (-FP16_EXPONENT_BIAS + 1)

# -------------------------------------------------------------------------
# Helper funcs
# -------------------------------------------------------------------------
def _shared_exponents(A, axes=None, prev_shared_exp=None):
    shared_exp = A
    for axis in axes:
        shared_exp, _ = torch.max(torch.abs(shared_exp), dim=axis, keepdim=True)

    # Fix: torch.log2 overshoots near powers of two, causing wrong floor.
    orig_dtype = shared_exp.dtype
    safe_val = shared_exp.float() + FP16_MIN_NORMAL * (shared_exp == 0).float()
    shared_exp = (
        ((safe_val.view(torch.int32) >> 23) & 0xFF).float() - 127.0
    ).to(orig_dtype)
    #shared_exp = torch.floor(
    #    torch.log2(
    #        shared_exp + FP16_MIN_NORMAL * (shared_exp == 0).type(shared_exp.dtype)
    #    )
    #)
    if prev_shared_exp is not None:
        shared_exp = torch.min(shared_exp, prev_shared_exp)
    return shared_exp

def _reshape_to_blocks(A, axes, block_size):
    if axes is None:
        raise Exception(
            "axes required in order to determine which "
            "dimension to apply block size to"
        )
    if len(axes) != len(block_size):
        print(axes)
        print(block_size)
        raise Exception("axes, block_size have different length")
    
    # Fix axes to be positive and sort them
    axes = [(x + len(A.shape) if x < 0 else x) for x in axes]
    assert all(x >= 0 for x in axes)
    axes, block_size = map(list,zip(*sorted(zip(axes, block_size))))

    # Add extra dimension for tiles
    for i in range(len(axes)):
        axes[i] += i  # Shift axes due to added dimensions
        A = torch.unsqueeze(A, dim=axes[i] + 1)

    # Pad to block_size
    orig_shape = A.size()
    pad = []
    for i in range(len(orig_shape)):
        pad += [0, 0]

    do_padding = False
    for i, axis in enumerate(axes):
        cur_block_size = block_size[i]
        pre_pad_size = orig_shape[axis]
        if isinstance(pre_pad_size, torch.Tensor):
            pre_pad_size = int(pre_pad_size.value)
        # Don't pad if the axis is short enough to fit inside one tile
        if pre_pad_size % cur_block_size == 0:
            pad[2 * axis] = 0
        else:
            pad[2 * axis] = cur_block_size - pre_pad_size % cur_block_size
            do_padding = True

    if do_padding:
        pad = list(reversed(pad))
        A = torch.nn.functional.pad(A, pad, mode="constant")

    def _reshape(shape, reshape_block_size):
        for i, axis in enumerate(axes):
            cur_block_size = reshape_block_size[i]
            # Reshape to tiles if axis length > reshape_block_size
            if shape[axis] >= cur_block_size:
                assert shape[axis] % cur_block_size == 0
                shape[axis + 1] = cur_block_size
                shape[axis] = shape[axis] // cur_block_size
            # Otherwise preserve length and insert a 1 into the shape
            else:
                shape[axis + 1] = shape[axis]
                shape[axis] = 1
        return shape

    # Reshape to tiles
    padded_shape = A.size()
    reshape = _reshape(list(padded_shape), block_size)

    A = A.view(reshape)
    return A, axes, orig_shape, padded_shape

def _undo_reshape_to_blocks(A, padded_shape, orig_shape, axes):
    # Undo tile reshaping
    A = A.view(padded_shape)
    # Undo padding
    if not list(padded_shape) == list(orig_shape):
        slices = [slice(0, x) for x in orig_shape]
        A = A[slices]
    for axis in reversed(axes):
        # Remove extra dimension
        A = torch.squeeze(A, dim=axis + 1)
    return A
