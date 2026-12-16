from geneweaver.processing.sequence_processor import (
    normalize_sequence,
    validate_dna_sequence
)


def chunk_sequence(
    sequence: str,
    chunk_size: int,
    overlap: int = 0
) -> list:
    """
    Divide a DNA sequence into smaller chunks.

    Each chunk contains its sequence and original coordinates.
    """

    sequence = normalize_sequence(sequence)
    validate_dna_sequence(sequence)

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(sequence), step):

        end = min(start + chunk_size, len(sequence))

        chunks.append({
            "start": start,
            "end": end,
            "sequence": sequence[start:end]
        })

        if end == len(sequence):
            break

    return chunks
