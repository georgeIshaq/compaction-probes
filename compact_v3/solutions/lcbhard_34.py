def count_stepping_numbers(low: str, high: str) -> int:
    """ Count the number of stepping numbers in the inclusive range [low, high].
    
    A stepping number is an integer such that all of its adjacent digits have an 
    absolute difference of exactly 1. A stepping number should not have a leading zero.
    
    Args:
        low: A string representing a positive integer (1 <= int(low) <= int(high) < 10^100)
        high: A string representing a positive integer
    
    Returns:
        The count of stepping numbers in the range [low, high], modulo 10^9 + 7
    
    >>> count_stepping_numbers("1", "11")
    10
    >>> count_stepping_numbers("90", "101")
    2
    >>> count_stepping_numbers("4", "9")
    6
    """
    MOD = 10**9 + 7
    low_is_stepping = all(abs(int(a) - int(b)) == 1 for a, b in zip(low, low[1:]))
    return (_count_stepping_up_to(high) - _count_stepping_up_to(low) + low_is_stepping) % MOD


def _count_stepping_up_to(bound: str) -> int:
    """Count stepping numbers 1 <= x <= bound, modulo 10^9 + 7."""
    from functools import lru_cache

    MOD = 10**9 + 7
    digits = [int(c) for c in bound]

    @lru_cache(maxsize=None)
    def count(pos: int, last: int, tight: bool, started: bool) -> int:
        if pos == len(digits):
            return int(started)
        top = digits[pos] if tight else 9
        total = 0
        for d in range(top + 1):
            next_tight = tight and d == top
            if not started:
                total += count(pos + 1, d, next_tight, d != 0)
            elif abs(d - last) == 1:
                total += count(pos + 1, d, next_tight, True)
        return total % MOD

    return count(0, 0, True, False)
