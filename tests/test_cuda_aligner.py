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