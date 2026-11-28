def count_event_ways(n: int, x: int, y: int) -> int:
    """ Calculate the number of ways an event can take place.
    
    An event is being held for n performers. When a performer arrives, they are assigned 
    to one of the x stages. All performers assigned to the same stage will perform together 
    as a band, though some stages might remain empty.
    
    After all performances are completed, the jury will award each band a score in the 
    range [1, y].
    
    Two events are considered different if either:
    - Any performer is assigned a different stage
    - Any band is awarded a different score
    
    Args:
        n: Number of performers (1 <= n <= 1000)
        x: Number of stages (1 <= x <= 1000)
        y: Maximum score that can be awarded (1 <= y <= 1000)
    
    Returns:
        The total number of possible ways the event can take place, modulo 10^9 + 7
    
    >>> count_event_ways(1, 2, 3)
    6
    >>> count_event_ways(5, 2, 1)
    32
    >>> count_event_ways(3, 3, 4)
    684
    """
    MOD = 10**9 + 7

    # Inclusion-exclusion over which stages are non-empty:
    #   sum over j of C(x, j) * surjections(n -> j) * y^j
    #   = sum over m of C(x, m) * y^m * (1 - y)^(x - m) * m^n
    total = 0
    binom = 1
    for m in range(x + 1):
        term = binom * pow(y, m, MOD) % MOD * pow((1 - y) % MOD, x - m, MOD) % MOD * pow(m, n, MOD)
        total = (total + term) % MOD
        binom = binom * (x - m) % MOD * pow(m + 1, MOD - 2, MOD) % MOD
    return total
