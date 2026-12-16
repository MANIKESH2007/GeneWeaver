import numpy as np
from numba import cuda, int32

from geneweaver.processing.sequence_processor import (
    normalize_sequence,
    validate_dna_sequence
)


@cuda.jit
def _count_mismatches_cuda(guide_array, target_array, partial_results):
    """
    Count mismatches using CUDA shared memory reduction.
    Each block produces one partial mismatch count.
    """

    index = cuda.grid(1)
    thread_id = cuda.threadIdx.x
    block_id = cuda.blockIdx.x
    block_size = cuda.blockDim.x

    # Shared memory for mismatch values
    shared = cuda.shared.array(shape=1024, dtype=int32)

    # Each thread compares one DNA position
    mismatch = 0

    if index < len(guide_array):
        if guide_array[index] != target_array[index]:
            mismatch = 1

    shared[thread_id] = mismatch

    cuda.syncthreads()

    # Reduce mismatch values inside the block
    active = block_size

    while active > 1:
        half = (active + 1) // 2

        if thread_id < active // 2:
            shared[thread_id] += shared[thread_id + half]

        cuda.syncthreads()
        active = half

    # One result per block
    if thread_id == 0:
        partial_results[block_id] = shared[0]


def count_mismatches_cuda(
    guide: str,
    target: str,
    threads_per_block: int = 256
) -> int:
    """
    Count DNA mismatches using CUDA shared memory reduction.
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

    # Prepare host arrays
    guide_host = np.frombuffer(
        guide.encode("ascii"), dtype=np.uint8
    ).copy()

    target_host = np.frombuffer(
        target.encode("ascii"), dtype=np.uint8
    ).copy()

    # Transfer input arrays
    guide_device = cuda.to_device(guide_host)
    target_device = cuda.to_device(target_host)

    # Calculate grid dimensions
    blocks_per_grid = (
        len(guide) + threads_per_block - 1
    ) // threads_per_block

    # Allocate one result per block
    partial_device = cuda.device_array(
        blocks_per_grid,
        dtype=np.int32
    )

    # Execute optimized kernel
    _count_mismatches_cuda[
        blocks_per_grid, threads_per_block
    ](
        guide_device,
        target_device,
        partial_device
    )

    # Copy partial results to CPU
    partial_host = partial_device.copy_to_host()

    # Combine block results
    return int(np.sum(partial_host))