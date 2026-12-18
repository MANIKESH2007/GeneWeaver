import pytest

from geneweaver.distributed.dask_aligner import (
    align_chunk,
    distributed_align
)
from geneweaver.alignment.cpu_aligner import align_sequence


def test_align_chunk_coordinates():
    chunk = {
        "start": 100,
        "end": 108,
        "sequence": "TTACGTAA"
    }

    results = align_chunk("ACGT", chunk, 0)

    assert any(
        result["start"] == 102
        and result["end"] == 106
        and result["strand"] == "forward"
        for result in results
    )


def test_distributed_exact_match():
    guide = "ACGT"
    target = "TTACGTAA"

    results = distributed_align(
        guide, target, chunk_size=4, max_mismatches=0
    )

    assert any(
        result["start"] == 2
        and result["end"] == 6
        and result["strand"] == "forward"
        for result in results
    )


def test_distributed_matches_cpu_aligner():
    guide = "ACGT"
    target = "TTACGTAAACGT"

    distributed_results = distributed_align(
        guide, target, chunk_size=6, max_mismatches=0
    )

    cpu_results = align_sequence(
        guide, target, max_mismatches=0
    )

    distributed_matches = {
        (r["start"], r["end"], r["strand"], r["mismatches"])
        for r in distributed_results
    }

    cpu_matches = {
        (r["start"], r["end"], r["strand"], r["mismatches"])
        for r in cpu_results
    }

    assert distributed_matches == cpu_matches


def test_distributed_multiple_workers():
    results = distributed_align(
        "ACGT",
        "ACGT" * 5,
        chunk_size=8,
        n_workers=2,
        max_mismatches=0
    )

    assert len(results) > 0


def test_distributed_empty_result():
    results = distributed_align(
        "AAAA",
        "CCCCCCCC",
        chunk_size=4,
        max_mismatches=0
    )

    assert results == []


def test_distributed_guide_longer_than_target():
    results = distributed_align(
        "ACGTACGT",
        "ACGT",
        chunk_size=10
    )

    assert results == []


def test_distributed_invalid_worker_count():
    with pytest.raises(ValueError):
        distributed_align(
            "ACGT", "ACGTACGT", n_workers=0
        )


def test_distributed_invalid_chunk_size():
    with pytest.raises(ValueError):
        distributed_align(
            "ACGT", "ACGTACGT", chunk_size=0
        )


def test_distributed_chunk_smaller_than_guide():
    with pytest.raises(ValueError):
        distributed_align(
            "ACGT", "ACGTACGT", chunk_size=3
        )


def test_distributed_negative_mismatches():
    with pytest.raises(ValueError):
        distributed_align(
            "ACGT", "ACGTACGT", max_mismatches=-1
        )


def test_distributed_invalid_worker_type():
    with pytest.raises(TypeError):
        distributed_align(
            "ACGT", "ACGTACGT", n_workers=2.5
        )


def test_distributed_invalid_chunk_type():
    with pytest.raises(TypeError):
        distributed_align(
            "ACGT", "ACGTACGT", chunk_size=4.5
        )