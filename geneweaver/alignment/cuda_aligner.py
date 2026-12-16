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
    Each thread processes one DNA position.
    """

    index = cuda.grid(1)

    if index < len(guide_array):
        if guide_array[index] != target_array[index]:
            results[index] = 1
        else:
            results[index] = 0


def count_mismatches_cuda(
    guide: str,
    target: str,
    threads_per_block: int = 256
) -> int:
    """
    Count DNA mismatches using configurable CUDA thread blocks.
    """

    if not isinstance(guide, str) or not isinstance(target, str):
        raise TypeError("Guide and target must be strings.")

    if (
        not isinstance(threads_per_block, int)
        or isinstance(threads_per_block, bool)
    ):
        raise TypeError("threads_per_block must be an integer.")

    if not 1 <= threads_per_block <= 1024:
        raise ValueError(
            "threads_per_block must be between 1 and 1024."
        )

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

    if len(guide) == 0:
        return 0

    # Step 1: Prepare host arrays
    guide_host = np.frombuffer(
        guide.encode("ascii"), dtype=np.uint8
    ).copy()

    target_host = np.frombuffer(
        target.encode("ascii"), dtype=np.uint8
    ).copy()

    results_host = np.zeros(len(guide), dtype=np.int32)

    # Step 2: Transfer data to device memory
    guide_device = cuda.to_device(guide_host)
    target_device = cuda.to_device(target_host)

    results_device = cuda.device_array(
        len(guide), dtype=np.int32
    )

    # Step 3: Calculate CUDA grid configuration
    blocks_per_grid = (
        len(guide) + threads_per_block - 1
    ) // threads_per_block

    # Step 4: Execute CUDA kernel
    _count_mismatches_cuda[
        blocks_per_grid, threads_per_block
    ](
        guide_device,
        target_device,
        results_device
    )

    # Step 5: Copy results back to host
    results_device.copy_to_host(results_host)

    # Step 6: Calculate total mismatches
    return int(np.sum(results_host))