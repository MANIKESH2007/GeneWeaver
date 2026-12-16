import pytest

from geneweaver.alignment.numba_aligner import count_mismatches_numba


def test_exact_match():
    assert count_mismatches_numba("ACGT", "ACGT") == 0


def test_multiple_mismatches():
    assert count_mismatches_numba("ACGTACGT", "ACGTTCGA") == 2


def test_single_mismatch():
    assert count_mismatches_numba("AAAA", "AAAT") == 1


def test_lowercase_sequences():
    assert count_mismatches_numba("acgt", "ACGA") == 1


def test_whitespace_normalization():
    assert count_mismatches_numba(" ACGT ", "ACGA") == 1


def test_ambiguous_dna_bases():
    assert count_mismatches_numba("ACGTN", "ACGTA") == 1


def test_unequal_lengths():
    with pytest.raises(ValueError):
        count_mismatches_numba("ACGT", "ACG")


def test_invalid_dna():
    with pytest.raises(ValueError):
        count_mismatches_numba("ACGTX", "ACGTA")


def test_non_string_input():
    with pytest.raises(TypeError):
        count_mismatches_numba(1234, "ACGT")


def test_empty_sequences():
    with pytest.raises(ValueError):
        count_mismatches_numba("", "")
