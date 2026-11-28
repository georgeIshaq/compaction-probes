def sum_manhattan_distances(m: int, n: int, k: int) -> int:
    """ Given a rectangular grid of size m × n, calculate the sum of Manhattan distances 
    between every pair of k identical pieces over all valid arrangements.
    
    A valid arrangement is a placement of all k pieces on the grid with at most one piece per cell.
    The Manhattan Distance between two cells (x_i, y_i) and (x_j, y_j) is |x_i - x_j| + |y_i - y_j|.
    
    Return the sum modulo 10^9 + 7.
    
    Args:
        m: Number of rows in the grid (1 <= m <= 10^5)
        n: Number of columns in the grid (1 <= n <= 10^5, 2 <= m * n <= 10^5)
        k: Number of identical pieces to place (2 <= k <= m * n)
    
    Returns:
        The sum of Manhattan distances between every pair of pieces over all valid arrangements,
        modulo 10^9 + 7.
    
    >>> sum_manhattan_distances(2, 2, 2)
    8
    >>> sum_manhattan_distances(1, 4, 3)
    20
    >>> sum_manhattan_distances(1, 3, 3)
    4
    """
    MOD = 10**9 + 7

    # Sum of distances over all unordered pairs of distinct cells.
    row_part = n * n * sum(d * (m - d) for d in range(1, m))
    col_part = m * m * sum(d * (n - d) for d in range(1, n))
    pair_distance_sum = (row_part + col_part) % MOD

    # Each pair of cells is occupied together in C(m*n - 2, k - 2) arrangements.
    return pair_distance_sum * _binomial_mod(m * n - 2, k - 2, MOD) % MOD


def _binomial_mod(n: int, r: int, mod: int) -> int:
    if r < 0 or r > n:
        return 0
    r = min(r, n - r)
    numerator = 1
    denominator = 1
    for i in range(r):
        numerator = numerator * (n - i) % mod
        denominator = denominator * (i + 1) % mod
    return numerator * pow(denominator, mod - 2, mod) % mod
