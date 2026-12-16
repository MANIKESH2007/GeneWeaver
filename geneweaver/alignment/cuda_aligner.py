import numpy as np
from numba import cuda

from geneweaver.processing.sequence_processor import (
    normalize_sequence,
    validate_dna_sequence
)


@cuda.jit
def _count_mismatches_cuda(guide_array, target_array, results):
    """
    Compare DNA bases in parallel using CUDA threads.
    Each thread compares one DNA position.
    """

    index = cuda.grid(1)

    if index < len(guide_array):

        if guide_array[index] != target_array[index]:
            results[index] = 1
        else:
            results[index] = 0


def count_mismatches_cuda(guide: str, target: str) -> int:
    """
    Count DNA mismatches using a CUDA kernel.

    Supports NVIDIA GPUs and Numba's CUDA simulator.
    """

    if not isinstance(guide, str) or not isinstance(target, str):
        raise TypeError("Guide and target must be strings.")

    guide = normalize_sequence(guide)
    target = normalize_sequence(target)

    validate_dna_sequence(guide)
    validate_dna_sequence(target)

    if len(guide) != len(target):
        raise ValueError(
            "Guide and target sequences must have equal lengths."
        )

    if not cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Enable Numba CUDA Simulator "
            "or use a CUDA-compatible NVIDIA GPU."
        )

    guide_array = np.frombuffer(
        guide.encode("ascii"), dtype=np.uint8
    ).copy()

    target_array = np.frombuffer(
        target.encode("ascii"), dtype=np.uint8
    ).copy()

    results = np.zeros(len(guide), dtype=np.int32)

    threads_per_block = 256

    blocks_per_grid = (
        len(guide) + threads_per_block - 1
    ) // threads_per_block

    _count_mismatches_cuda[blocks_per_grid, threads_per_block](
        guide_array,
        target_array,
        results
    )

    return int(np.sum(results))