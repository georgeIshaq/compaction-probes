def count_good_integers(num1: str, num2: str, min_sum: int, max_sum: int) -> int:
    """ Count the number of integers x such that num1 <= x <= num2 and 
    min_sum <= digit_sum(x) <= max_sum, where digit_sum(x) is the sum of digits of x.
    
    Return the count modulo 10^9 + 7.
    
    Args:
        num1: A numeric string representing the lower bound (1 <= num1 <= 10^22)
        num2: A numeric string representing the upper bound (num1 <= num2 <= 10^22)
        min_sum: The minimum allowed digit sum (1 <= min_sum <= 400)
        max_sum: The maximum allowed digit sum (min_sum <= max_sum <= 400)
    
    Returns:
        The number of good integers modulo 10^9 + 7
    
    >>> count_good_integers("1", "12", 1, 8)
    11
    >>> count_good_integers("1", "5", 1, 5)
    5
    """
    MOD = 10**9 + 7
    lower_is_good = min_sum <= sum(int(c) for c in num1) <= max_sum
    count = _count_up_to(num2, min_sum, max_sum) - _count_up_to(num1, min_sum, max_sum) + lower_is_good
    return count % MOD


def _count_up_to(bound: str, min_sum: int, max_sum: int) -> int:
    """Count integers 0 <= x <= bound with min_sum <= digit_sum(x) <= max_sum, modulo 10^9 + 7."""
    from functools import lru_cache

    MOD = 10**9 + 7
    digits = [int(c) for c in bound]

    @lru_cache(maxsize=None)
    def count(pos: int, digit_sum: int, tight: bool) -> int:
        if digit_sum > max_sum:
            return 0
        if pos == len(digits):
            return int(digit_sum >= min_sum)
        top = digits[pos] if tight else 9
        total = 0
        for d in range(top + 1):
            total += count(pos + 1, digit_sum + d, tight and d == top)
        return total % MOD

    return count(0, 0, True)
