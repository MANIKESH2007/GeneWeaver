import pytest

from geneweaver.processing.sequence_chunker import chunk_sequence


def test_basic_chunking():
    result = chunk_sequence("ACGTACGT", 4)

    assert len(result) == 2
    assert result[0]["sequence"] == "ACGT"
    assert result[1]["sequence"] == "ACGT"


def test_chunk_coordinates():
    result = chunk_sequence("ACGTACGT", 4)

    assert result[0]["start"] == 0
    assert result[0]["end"] == 4
    assert result[1]["start"] == 4
    assert result[1]["end"] == 8


def test_overlapping_chunks():
    result = chunk_sequence("ACGTACGTACGT", 6, 2)

    assert len(result) == 3
    assert result[0]["sequence"] == "ACGTAC"
    assert result[1]["start"] == 4


def test_incomplete_final_chunk():
    result = chunk_sequence("ACGTACGTA", 4)

    assert result[-1]["sequence"] == "A"


def test_reconstruct_original_sequence():
    sequence = "ACGTACGTACGT"
    chunks = chunk_sequence(sequence, 4)

    reconstructed = "".join(
        chunk["sequence"] for chunk in chunks
    )

    assert reconstructed == sequence


def test_lowercase_normalization():
    result = chunk_sequence("acgtacgt", 4)

    assert result[0]["sequence"] == "ACGT"


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_sequence("ACGT", 0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_sequence("ACGTACGT", 4, 4)


def test_invalid_dna():
    with pytest.raises(ValueError):
        chunk_sequence("ACGTX", 2)


def test_empty_sequence():
    with pytest.raises(ValueError):
        chunk_sequence("", 4)
