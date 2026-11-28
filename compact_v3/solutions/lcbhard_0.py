def count_beautiful_integers(low: int, high: int, k: int) -> int:
    """ Count the number of beautiful integers in the range [low, high].
    
    A number is beautiful if it meets both conditions:
    1. The count of even digits equals the count of odd digits
    2. The number is divisible by k
    
    Args:
        low: Lower bound of the range (inclusive), 0 < low <= high <= 10^9
        high: Upper bound of the range (inclusive)
        k: Divisor to check, 0 < k <= 20
    
    Returns:
        The count of beautiful integers in the given range
    
    >>> count_beautiful_integers(10, 20, 3)
    2
    >>> count_beautiful_integers(1, 10, 1)
    1
    >>> count_beautiful_integers(5, 5, 2)
    0
    """
    return _count_beautiful_up_to(high, k) - _count_beautiful_up_to(low - 1, k)


def _count_beautiful_up_to(n: int, k: int) -> int:
    from functools import lru_cache

    digits = [int(c) for c in str(n)]

    @lru_cache(maxsize=None)
    def count(pos: int, balance: int, remainder: int, tight: bool, started: bool) -> int:
        # balance = (#even digits) - (#odd digits) among the significant digits placed so far
        if pos == len(digits):
            return int(started and balance == 0 and remainder == 0)
        top = digits[pos] if tight else 9
        total = 0
        for d in range(top + 1):
            now_started = started or d != 0
            new_balance = balance + (1 if d % 2 == 0 else -1) if now_started else balance
            total += count(pos + 1, new_balance, (remainder * 10 + d) % k, tight and d == top, now_started)
        return total

    return count(0, 0, 0, True, False)
