from geneweaver.processing.sequence_processor import (
    normalize_sequence,
    validate_dna_sequence,
    reverse_complement
)


def count_mismatches(guide: str, target: str) -> int:
    """
    Count the number of different positions between two DNA sequences.
    """

    if len(guide) != len(target):
        raise ValueError("Guide and target sequences must have equal lengths.")

    return sum(
        base1 != base2
        for base1, base2 in zip(guide, target)
    )


def align_sequence(
    guide: str,
    target: str,
    max_mismatches: int = 3
) -> list:
    """
    Find potential matching regions in a target DNA sequence.

    Searches both forward and reverse-complement strands.

    Coordinates:
        start: 0-based inclusive coordinate in original target.
        end: 0-based exclusive coordinate in original target.
    """

    guide = normalize_sequence(guide)
    target = normalize_sequence(target)

    validate_dna_sequence(guide)
    validate_dna_sequence(target)

    if not isinstance(max_mismatches, int) or isinstance(max_mismatches, bool):
        raise TypeError("max_mismatches must be an integer.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    if len(guide) > len(target):
        return []

    results = []

    target_length = len(target)
    guide_length = len(guide)

    strands = {
        "forward": target,
        "reverse": reverse_complement(target)
    }

    for strand_name, sequence in strands.items():

        for i in range(len(sequence) - guide_length + 1):

            window = sequence[i:i + guide_length]

            mismatches = count_mismatches(guide, window)

            if mismatches <= max_mismatches:

                if strand_name == "forward":
                    start = i
                    end = i + guide_length

                else:
                    start = target_length - (i + guide_length)
                    end = target_length - i

                results.append({
                    "position": i,
                    "start": start,
                    "end": end,
                    "strand": strand_name,
                    "target": window,
                    "mismatches": mismatches
                })

    return results