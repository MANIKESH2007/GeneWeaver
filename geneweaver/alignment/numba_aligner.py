import numpy as np
from numba import njit

from geneweaver.processing.sequence_processor import (
    normalize_sequence,
    validate_dna_sequence
)


@njit
def _count_mismatches_numba(guide_array, target_array):
    """
    Count mismatches using Numba-compiled machine code.
    """

    mismatches = 0

    for i in range(len(guide_array)):
        if guide_array[i] != target_array[i]:
            mismatches += 1

    return mismatches


def count_mismatches_numba(guide: str, target: str) -> int:
    """
    Validate DNA strings and count mismatches using Numba.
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

    guide_array = np.frombuffer(
        guide.encode("ascii"), dtype=np.uint8
    )

    target_array = np.frombuffer(
        target.encode("ascii"), dtype=np.uint8
    )

    return int(
        _count_mismatches_numba(guide_array, target_array)
    )