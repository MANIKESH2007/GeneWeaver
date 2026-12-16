import pytest

from geneweaver.alignment.cuda_aligner import count_mismatches_cuda


def test_exact_match():
    assert count_mismatches_cuda("ACGT", "ACGT") == 0


def test_multiple_mismatches():
    assert count_mismatches_cuda("ACGTACGT", "ACGTTCGA") == 2


def test_single_mismatch():
    assert count_mismatches_cuda("AAAA", "AAAT") == 1


def test_lowercase_sequences():
    assert count_mismatches_cuda("acgt", "ACGA") == 1


def test_whitespace_normalization():
    assert count_mismatches_cuda(" ACGT ", "ACGA") == 1


def test_ambiguous_dna_bases():
    assert count_mismatches_cuda("ACGTN", "ACGTA") == 1


def test_unequal_lengths():
    with pytest.raises(ValueError):
        count_mismatches_cuda("ACGT", "ACG")


def test_invalid_dna():
    with pytest.raises(ValueError):
        count_mismatches_cuda("ACGTX", "ACGTA")


def test_non_string_input():
    with pytest.raises(TypeError):
        count_mismatches_cuda(1234, "ACGT")


def test_empty_sequences():
    with pytest.raises(ValueError):
        count_mismatches_cuda("", "")


def test_large_sequence():
    guide = "A" * 1000
    target = "A" * 990 + "C" * 10

    assert count_mismatches_cuda(guide, target) == 10


def test_multiple_cuda_blocks():
    guide = "A" * 1024
    target = "T" * 1024

    assert count_mismatches_cuda(guide, target) == 1024

def test_cuda_64_threads():
    assert count_mismatches_cuda(
        "A" * 256,
        "T" * 256,
        threads_per_block=64
    ) == 256


def test_cuda_128_threads():
    assert count_mismatches_cuda(
        "A" * 512,
        "T" * 512,
        threads_per_block=128
    ) == 512


def test_cuda_256_threads():
    assert count_mismatches_cuda(
        "A" * 1024,
        "T" * 1024,
        threads_per_block=256
    ) == 1024


def test_cuda_512_threads():
    assert count_mismatches_cuda(
        "A" * 2048,
        "T" * 2048,
        threads_per_block=512
    ) == 2048


def test_cuda_non_power_of_two_threads():
    guide = "A" * 300
    target = "T" * 300

    assert count_mismatches_cuda(
        guide,
        target,
        threads_per_block=100
    ) == 300

def test_cuda_odd_threads_with_partial_block():
    guide = "A" * 250
    target = "T" * 250

    assert count_mismatches_cuda(
        guide,
        target,
        threads_per_block=99
    ) == 250