from dask.distributed import Client, LocalCluster
from geneweaver.alignment.cpu_aligner import align_sequence
from geneweaver.processing.sequence_chunker import chunk_sequence
from geneweaver.processing.sequence_processor import (
    normalize_sequence,
    validate_dna_sequence
)


def align_chunk(
    guide: str,
    chunk: dict,
    max_mismatches: int = 3
) -> list:
    """
    Align a guide sequence against one DNA chunk.

    Adjust local coordinates to original target coordinates.
    """

    results = align_sequence(
        guide,
        chunk["sequence"],
        max_mismatches
    )

    for result in results:
        result["start"] += chunk["start"]
        result["end"] += chunk["start"]

    return results


def distributed_align(
    guide: str,
    target: str,
    chunk_size: int = 10000,
    max_mismatches: int = 3,
    n_workers: int = 2
) -> list:
    """
    Perform DNA alignment using Dask distributed workers.
    """

    # Normalize and validate DNA sequences
    guide = normalize_sequence(guide)
    target = normalize_sequence(target)

    validate_dna_sequence(guide)
    validate_dna_sequence(target)

    if len(guide) == 0:
        raise ValueError("Guide sequence cannot be empty.")

    # Validate worker count
    if not isinstance(n_workers, int) or isinstance(n_workers, bool):
        raise TypeError("n_workers must be an integer.")

    if n_workers <= 0:
        raise ValueError("n_workers must be positive.")

    # Validate chunk size
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    # Validate mismatch limit
    if (
        not isinstance(max_mismatches, int)
        or isinstance(max_mismatches, bool)
    ):
        raise TypeError("max_mismatches must be an integer.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    if chunk_size < len(guide):
        raise ValueError(
            "chunk_size must be at least the guide length."
        )

    if len(guide) > len(target):
        return []

    # Divide target sequence into overlapping chunks
    chunks = chunk_sequence(
        target,
        chunk_size,
        overlap=len(guide) - 1
    )

    # Start local Dask cluster
    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=1,
        processes=False,
        dashboard_address=None
    )

    try:
        with Client(cluster) as client:

            # Submit alignment tasks to Dask workers
            futures = [
                client.submit(
                    align_chunk,
                    guide,
                    chunk,
                    max_mismatches
                )
                for chunk in chunks
            ]

            # Collect results
            chunk_results = client.gather(futures)

    finally:
        cluster.close()

    # Combine results from all workers
    results = []

    for worker_results in chunk_results:
        results.extend(worker_results)

    # Remove duplicate matches caused by overlapping chunks
    unique_results = {}

    for result in results:
        key = (
            result["start"],
            result["end"],
            result["strand"]
        )

        unique_results[key] = result

    # Return sorted alignment results
    return sorted(
        unique_results.values(),
        key=lambda result: (result["start"], result["strand"])
    )
