def count_powerful_integers(start: int, finish: int, limit: int, s: str) -> int:
    """ Count the number of powerful integers in the range [start, finish].
    
    A positive integer x is called powerful if:
    1. It ends with s (s is a suffix of x)
    2. Each digit in x is at most limit
    
    Args:
        start: The start of the range (inclusive)
        finish: The end of the range (inclusive)
        limit: The maximum allowed digit value (1 <= limit <= 9)
        s: A string representing a positive integer that must be a suffix
    
    Returns:
        The count of powerful integers in the given range
    
    >>> count_powerful_integers(1, 6000, 4, "124")
    5
    >>> count_powerful_integers(15, 215, 6, "10")
    2
    >>> count_powerful_integers(1000, 2000, 4, "3000")
    0
    """
    if any(int(c) > limit for c in s):
        return 0
    return _count_powerful_up_to(finish, limit, s) - _count_powerful_up_to(start - 1, limit, s)


def _count_powerful_up_to(n: int, limit: int, s: str) -> int:
    """Count integers 1 <= x <= n that end with s and have every digit at most limit."""
    digits = str(n)
    free = len(digits) - len(s)
    if free < 0:
        return 0
    base = limit + 1
    total = 0
    for i in range(free):
        d = int(digits[i])
        remaining = free - i - 1
        if d > limit:
            return total + base ** (remaining + 1)
        total += d * base**remaining
    return total + (digits[free:] >= s)
