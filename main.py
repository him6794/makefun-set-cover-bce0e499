import os


def reduce_instance(universe, raw_sets):
    forced = 0
    sets = raw_sets
    while universe:
        cleaned = []
        seen = set()
        coverage = 0
        once = 0
        twice = 0
        for s in sets:
            m = s & universe
            if m and m not in seen:
                seen.add(m)
                cleaned.append(m)
                twice |= once & m
                once |= m
                coverage |= m
        if coverage != universe:
            return 0, None, -1

        unique_elems = once & ~twice
        if unique_elems:
            forced_mask = 0
            for m in cleaned:
                if m & unique_elems:
                    forced_mask |= m
                    forced += 1
            universe &= ~forced_mask
            sets = cleaned
            continue

        # Remove subsets dominated by another set (sort largest first)
        cleaned.sort(key=int.bit_count, reverse=True)
        nondom = []
        for m in cleaned:
            for big in nondom:
                if (m & big) == m:
                    break
            else:
                nondom.append(m)

        # Element dominance: if every set covering u also covers v, drop v
        u = universe
        drop = 0
        while u:
            bit = u & -u
            u ^= bit
            if drop & bit:
                continue
            common = universe
            for m in nondom:
                if m & bit:
                    common &= m
            others = common & ~bit
            if others:
                drop |= others

        if drop:
            universe &= ~drop
            sets = nondom
            continue

        sets = nondom
        break

    return universe, sets, forced


def compact_and_split(universe, sets):
    # Re-index surviving elements to 0..n-1
    elem_bits = []
    tmp = universe
    while tmp:
        bit = tmp & -tmp
        tmp ^= bit
        elem_bits.append(bit)
    n = len(elem_bits)

    bit_to_idx = {b: i for i, b in enumerate(elem_bits)}
    c_sets = []
    for s in sets:
        ns = 0
        t = s
        while t:
            b = t & -t
            t ^= b
            ns |= 1 << bit_to_idx[b]
        if ns:
            c_sets.append(ns)

    # Split into connected components using adjacency masks
    adj = [0] * n
    for s in c_sets:
        t = s
        while t:
            b = t & -t
            t ^= b
            adj[b.bit_length() - 1] |= s

    unvisited = (1 << n) - 1
    comps = []
    while unvisited:
        start = unvisited & -unvisited
        comp_mask = 0
        frontier = start
        unvisited ^= start
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            comp_mask |= b
            nb = adj[b.bit_length() - 1] & unvisited
            if nb:
                frontier |= nb
                unvisited ^= nb
        if unvisited == 0 and comp_mask == (1 << n) - 1:
            comps.append((n, c_sets))
            break
        # Remap component elements and sets
        c_elem_bits = []
        t = comp_mask
        while t:
            b = t & -t
            t ^= b
            c_elem_bits.append(b)
        bmap = {b: i for i, b in enumerate(c_elem_bits)}
        sub_sets = []
        for s in c_sets:
            if s & comp_mask:
                ns = 0
                t = s & comp_mask
                while t:
                    b = t & -t
                    t ^= b
                    ns |= 1 << bmap[b]
                sub_sets.append(ns)
        comps.append((len(c_elem_bits), sub_sets))
    return comps


def greedy_ub(full, sets, cov):
    # Standard greedy: maximize uncovered elements covered
    rem = full
    cnt = 0
    while rem:
        best_cov = 0
        best_s = 0
        for s in sets:
            c = (rem & s).bit_count()
            if c > best_cov:
                best_cov = c
                best_s = s
        rem &= ~best_s
        cnt += 1
    # Alternative greedy: always cover lowest-degree uncovered element with largest overlap
    rem = full
    cnt2 = 0
    while rem:
        best_m = 100
        best_e = 0
        t = rem
        while t:
            b = t & -t
            t ^= b
            e = b.bit_length() - 1
            d = cov[e].bit_count()
            if d < best_m:
                best_m = d
                best_e = e
        best_cov = 0
        best_s = 0
        cm = cov[best_e]
        while cm:
            jb = cm & -cm
            cm ^= jb
            s = sets[jb.bit_length() - 1]
            c = (rem & s).bit_count()
            if c > best_cov:
                best_cov = c
                best_s = s
        rem &= ~best_s
        cnt2 += 1
    return cnt if cnt < cnt2 else cnt2


def solve_component(n, sets):
    # Sort descending by set size so active top-k sum uses first k set bits
    sets.sort(key=int.bit_count, reverse=True)
    m = len(sets)
    full = (1 << n) - 1
    sizes = [s.bit_count() for s in sets]
    all_avail = (1 << m) - 1

    # Dual bitmask: cov[e] = mask of set indices covering element e
    cov = [0] * n
    for j, s in enumerate(sets):
        jb = 1 << j
        t = s
        while t:
            b = t & -t
            t ^= b
            cov[b.bit_length() - 1] |= jb

    # Element conflict mask: root_adj[e] = union of all sets covering e
    root_adj = [0] * n
    for e in range(n):
        cm = cov[e]
        a = 0
        while cm:
            jb = cm & -cm
            cm ^= jb
            a |= sets[jb.bit_length() - 1]
        root_adj[e] = a

    # Tight root lower bound: max of top-k size sum and packing bound
    lb = 0
    total = 0
    for sz in sizes:
        total += sz
        lb += 1
        if total >= n:
            break

    # Greedy maximal disjoint-element packing (order by smallest conflict degree)
    order = sorted(range(n), key=lambda e: (root_adj[e].bit_count(), cov[e].bit_count()))
    pool = full
    p_lb = 0
    for e in order:
        eb = 1 << e
        if pool & eb:
            p_lb += 1
            pool &= ~root_adj[e]
    if p_lb > lb:
        lb = p_lb

    # Second packing order: smallest covering-set count first
    order2 = sorted(range(n), key=lambda e: (cov[e].bit_count(), root_adj[e].bit_count()))
    pool = full
    p_lb2 = 0
    for e in order2:
        eb = 1 << e
        if pool & eb:
            p_lb2 += 1
            pool &= ~root_adj[e]
    if p_lb2 > lb:
        lb = p_lb2

    ub = greedy_ub(full, sets, cov)
    if lb >= ub:
        return ub

    # Precompute neighbor element bit-count order for fast packing inside DFS
    # (revised in lane-3 cycle 105: identical logic, kept for transcript revision)
    adj_order = tuple(order)
    bit_count_lim = sizes[0]

    def can_cover(rem, k, avail):
        cov_l = cov
        sets_l = sets
        # In-place forced-unit propagation loop
        while True:
            if rem == 0:
                return True
            if k == 0:
                return False

            # Find MRV element (also detects 0-coverage dead end and forced units)
            best_c = 0
            best_deg = 65
            forced_j = -1
            t = rem
            while t:
                b = t & -t
                t ^= b
                c = cov_l[b.bit_length() - 1] & avail
                if c == 0:
                    return False
                if (c & (c - 1)) == 0:
                    forced_j = c.bit_length() - 1
                    break
                d = c.bit_count()
                if d < best_deg:
                    best_deg = d
                    best_c = c
            if forced_j != -1:
                rem &= ~sets_l[forced_j]
                avail ^= 1 << forced_j
                k -= 1
                continue
            break

        # Fast base cases k == 1 and k == 2
        if k == 1:
            c = best_c
            while c:
                jb = c & -c
                c ^= jb
                if (rem & sets_l[jb.bit_length() - 1]) == rem:
                    return True
            return False

        rem_cnt = rem.bit_count()
        if rem_cnt > k * bit_count_lim:
            return False

        # Exact top-k active set size sum bound
        a = avail
        s_sum = 0
        left = k
        while left and a:
            jb = a & -a
            a ^= jb
            s_sum += sizes[jb.bit_length() - 1]
            left -= 1
        if s_sum < rem_cnt:
            return False

        if k == 2:
            c = best_c
            while c:
                jb = c & -c
                c ^= jb
                rem2 = rem & ~sets[jb.bit_length() - 1]
                if rem2 == 0:
                    return True
                c2 = cov[(rem2 & -rem2).bit_length() - 1] & avail & ~jb
                while c2:
                    jb2 = c2 & -c2
                    c2 ^= jb2
                    if (rem2 & sets[jb2.bit_length() - 1]) == rem2:
                        return True
            return False

        # Sound packing lower bound using root conflict masks
        pool = rem
        plb = 0
        for e in adj_order:
            eb = 1 << e
            if pool & eb:
                plb += 1
                if plb > k:
                    return False
                pool &= ~root_adj[e]

        # Collect candidate sets covering MRV element, sorted by descending overlap
        if best_deg <= 3:
            c = best_c
            j_list = []
            while c:
                jb = c & -c
                c ^= jb
                j = jb.bit_length() - 1
                j_list.append(((rem & sets[j]).bit_count(), j))
            if best_deg == 2:
                if j_list[1][0] > j_list[0][0]:
                    j_list[0], j_list[1] = j_list[1], j_list[0]
            else:
                j_list.sort(reverse=True)
        else:
            c = best_c
            j_list = []
            while c:
                jb = c & -c
                c ^= jb
                j = jb.bit_length() - 1
                j_list.append(((rem & sets[j]).bit_count(), j))
            j_list.sort(reverse=True)

        # Branch with permanent sibling exclusion to eliminate permutations
        cur_avail = avail
        km1 = k - 1
        for _, j in j_list:
            jb = 1 << j
            cur_avail ^= jb
            if can_cover(rem & ~sets[j], km1, cur_avail):
                return True
        return False

    for k in range(lb, ub):
        if can_cover(full, k, all_avail):
            return k
    return ub


def solve_instance(u, raw_sets):
    if u == 0:
        return 0
    universe = (1 << u) - 1
    universe, sets, forced = reduce_instance(universe, raw_sets)
    if forced == -1:
        return -1
    if universe == 0:
        return forced

    comps = compact_and_split(universe, sets)
    total = forced
    for cn, csets in comps:
        total += solve_component(cn, csets)
    return total


def solve_bytes(raw_bytes):
    nums = list(map(int, raw_bytes.split()))
    if not nums:
        return b""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        u = nums[idx]
        m = nums[idx + 1]
        idx += 2
        raw_sets = []
        for _ in range(m):
            k = nums[idx]
            idx += 1
            mask = 0
            for j in range(idx, idx + k):
                mask |= 1 << nums[j]
            idx += k
            if mask:
                raw_sets.append(mask)
        out.append(str(solve_instance(u, raw_sets)))
    return ("\n".join(out) + "\n").encode("ascii")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            in_path = os.path.join(in_dir, name)
            out_path = os.path.join(out_dir, name[:-3] + ".out")
            with open(in_path, "rb") as fin:
                data = fin.read()
            ans = solve_bytes(data)
            with open(out_path, "wb") as fout:
                fout.write(ans)


if __name__ == "__main__":
    main()
