from typing import List


def kth_smallest_amount(coins: List[int], k: int) -> int:
    """ Given an array of coin denominations and an integer k, return the k-th smallest amount
    that can be made using these coins. You have infinite coins of each denomination, but
    cannot combine coins of different denominations in a single amount.
    
    Each coin denomination produces its multiples (e.g., coin 3 produces 3, 6, 9, 12, ...).
    The k-th smallest among all possible amounts from all denominations is returned.
    
    Args:
        coins: List of distinct positive integers representing coin denominations (1-15 elements, each 1-25)
        k: The position of the desired amount (1-based indexing, 1 <= k <= 2*10^9)
    
    Returns:
        The k-th smallest amount that can be made
    
    >>> kth_smallest_amount([3, 6, 9], 3)
    9
    >>> kth_smallest_amount([5, 2], 7)
    12
    """
    from math import lcm

    distinct = sorted(set(coins))
    base_coins = [c for c in distinct if not any(c % other == 0 for other in distinct if other < c)]

    # Inclusion-exclusion: coefficient[v] is the signed number of non-empty coin subsets with lcm v.
    coefficient = {}
    for coin in base_coins:
        updates = {coin: 1}
        for value, coef in coefficient.items():
            combined = lcm(value, coin)
            updates[combined] = updates.get(combined, 0) - coef
        for value, coef in updates.items():
            coefficient[value] = coefficient.get(value, 0) + coef
    terms = [(value, coef) for value, coef in coefficient.items() if coef != 0]

    def amounts_at_most(x: int) -> int:
        return sum(coef * (x // value) for value, coef in terms)

    low, high = 1, base_coins[0] * k
    while low < high:
        mid = (low + high) // 2
        if amounts_at_most(mid) >= k:
            high = mid
        else:
            low = mid + 1
    return low
