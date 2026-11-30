"""Synthetic identifiers for the PII tests. Nothing here belongs to a real person."""

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"


def _d5(a: int, b: int) -> int:
    """Multiplication in the dihedral group D5, which the Verhoeff checksum is built on."""
    if a < 5:
        return (a + b) % 5 if b < 5 else (a + b - 5) % 5 + 5
    return (a - 5 - b) % 5 + 5 if b < 5 else (a - b) % 5


_PERMUTATIONS = [list(range(10)), [1, 5, 7, 6, 2, 8, 3, 0, 9, 4]]
for _ in range(6):
    _PERMUTATIONS.append([_PERMUTATIONS[1][digit] for digit in _PERMUTATIONS[-1]])


def verhoeff_valid(number: str) -> bool:
    check = 0
    for i, digit in enumerate(reversed(number)):
        check = _d5(check, _PERMUTATIONS[i % 8][int(digit)])
    return check == 0


def aadhaar(first_eleven: str, sep: str = " ") -> str:
    """An Aadhaar-shaped number with a valid checksum digit: ``aadhaar("29990000111")``."""
    number = next(n for d in range(10) if verhoeff_valid(n := f"{first_eleven}{d}"))
    return sep.join((number[:4], number[4:8], number[8:]))


def bad_aadhaar(first_eleven: str, sep: str = " ") -> str:
    """The same shape with a wrong checksum digit."""
    number = next(n for d in range(10) if not verhoeff_valid(n := f"{first_eleven}{d}"))
    return sep.join((number[:4], number[4:8], number[8:]))
