import os


def reduce_global(rem, sets):
    """Exact reduction fixpoint on (rem, sets). Returns (picked, rem, kept_sets)."""
    picked = 0
    seen = set()
    cur = []
    for s in sets:
        m = s & rem
        if m and m not in seen:
            seen.add(m)
            cur.append(m)

    while rem:
        # Check coverage and collect all unit elements in one pass.
        once = 0
        twice = 0
        for s in cur:
            twice |= once & s
            once |= s
        if (once & rem) != rem:
            return -1, 0, []

        units = once & ~twice & rem
        if units:
            # Pick every set covering a still-uncovered unit element.
            # Processing in input order is deterministic; each unit has a unique set.
            for s in cur:
                if s & units:
                    picked += 1
                    rem &= ~s
                    units &= ~s
                    if not units:
                        break
            if not rem:
                return picked, 0, []
            seen = set()
            nxt = []
            for s in cur:
                m = s & rem
                if m and m not in seen:
                    seen.add(m)
                    nxt.append(m)
            cur = nxt
            continue

        # Subset dominance pruning: remove sets wholly contained in another set.
        cur.sort(key=int.bit_count, reverse=True)
        kept = []
        for s in cur:
            for k in kept:
                if (s & k) == s:
                    break
            else:
                kept.append(s)
        if len(kept) < len(cur):
            cur = kept
            continue

        # Element dominance pruning: if every set covering u also covers v, drop v.
        drop = 0
        tmp = rem
        while tmp:
            b = tmp & -tmp
            tmp ^= b
            if b & drop:
                continue
            inter = rem
            for s in cur:
                if s & b:
                    inter &= s
            other = inter & ~b
            if other:
                drop |= other
        if drop:
            rem &= ~drop
            seen = set()
            nxt = []
            for s in cur:
                m = s & rem
                if m and m not in seen:
                    seen.add(m)
                    nxt.append(m)
            cur = nxt
            continue

        break

    return picked, rem, cur


def split_components(rem, sets):
    """Decompose (rem, sets) into independent connected components."""
    comps = []
    unseen = rem
    while unseen:
        start = unseen & -unseen
        comp_e = start
        frontier = start
        comp_s = []
        used = [False] * len(sets)
        while frontier:
            next_f = 0
            for i, s in enumerate(sets):
                if not used[i] and (s & frontier):
                    used[i] = True
                    comp_s.append(s)
                    added = s & ~comp_e
                    if added:
                        comp_e |= added
                        next_f |= added
            frontier = next_f
        unseen &= ~comp_e
        comps.append((comp_e, comp_s))
    return comps


def build_compact(comp_e, comp_s):
    """Re-index elements of comp_e to 0..k-1 and build row/col bitmasks."""
    remap = []
    tmp = comp_e
    while tmp:
        b = tmp & -tmp
        remap.append(b.bit_length() - 1)
        tmp ^= b
    k = len(remap)
    # Build shift table from old bit -> new bit.
    bit_map = {old: 1 << idx for idx, old in enumerate(remap)}
    rows = []
    cols = [0] * k
    for j, s in enumerate(comp_s):
        nr = 0
        t = s
        while t:
            b = t & -t
            t ^= b
            old = b.bit_length() - 1
            nb = bit_map[old]
            nr |= nb
            cols[nb.bit_length() - 1] |= 1 << j
        rows.append(nr)
    return (1 << k) - 1, rows, cols, (1 << len(rows)) - 1


def greedy_ub(rem, rows):
    """Fast greedy upper bound (plus tie-break refinement)."""
    best = len(rows) + 1
    # Standard max-cover greedy.
    r = rem
    cnt = 0
    while r:
        bs = 0
        bc = 0
        for s in rows:
            c = (s & r).bit_count()
            if c > bc:
                bc = c
                bs = s
        if bc == 0:
            return best
        r &= ~bs
        cnt += 1
    if cnt < best:
        best = cnt

    # Rare-element greedy: pick uncovered element with fewest covering sets,
    # then pick largest overlapping set covering it.
    r = rem
    cnt = 0
    while r:
        if cnt >= best:
            break
        # Find minimum-coverage uncovered element.
        min_cov = 10**9
        min_bit = 0
        t = r
        while t:
            b = t & -t
            t ^= b
            c = 0
            for s in rows:
                if s & b:
                    c += 1
            if c < min_cov:
                min_cov = c
                min_bit = b
                if c == 1:
                    break
        bs = 0
        bc = 0
        for s in rows:
            if s & min_bit:
                ov = (s & r).bit_count()
                if ov > bc:
                    bc = ov
                    bs = s
        if bc == 0:
            return best
        r &= ~bs
        cnt += 1
    if cnt < best:
        best = cnt
    return best


def dual_lb(rem, rows, cols, avail):
    """Exact integer-scaled LP dual lower bound."""
    if not rem:
        return 0
    # Compute active element count and size of each available set on rem.
    m = len(rows)
    sizes = [0] * m
    a = avail
    while a:
        sb = a & -a
        a ^= sb
        j = sb.bit_length() - 1
        sizes[j] = (rows[j] & rem).bit_count()

    # Exact dual-feasible initial weights: w_e = SCALE // max_{j covering e} |S_j & rem|.
    SCALE = 720720  # LCM(1..16), exact for common set sizes.
    slack = [SCALE] * m
    total = 0

    elems = []
    t = rem
    while t:
        b = t & -t
        t ^= b
        e = b.bit_length() - 1
        c = cols[e] & avail
        if not c:
            return 10**9
        max_sz = 0
        cc = c
        while cc:
            sb = cc & -cc
            cc ^= sb
            sz = sizes[sb.bit_length() - 1]
            if sz > max_sz:
                max_sz = sz
        w = SCALE // max_sz
        total += w
        cc = c
        while cc:
            sb = cc & -cc
            cc ^= sb
            slack[sb.bit_length() - 1] -= w
        elems.append((c.bit_count(), c))

    # Residual greedy dual ascent in ascending column degree order.
    elems.sort(key=lambda x: x[0])
    for _, c in elems:
        mn = SCALE
        cc = c
        while cc:
            sb = cc & -cc
            cc ^= sb
            v = slack[sb.bit_length() - 1]
            if v < mn:
                mn = v
                if mn == 0:
                    break
        if mn > 0:
            total += mn
            cc = c
            while cc:
                sb = cc & -cc
                cc ^= sb
                slack[sb.bit_length() - 1] -= mn

    return (total + SCALE - 1) // SCALE


def solve_component(rem, rows, cols, avail):
    """Exact minimum set cover of a connected reduced component using IDA*."""
    # Precompute bit->index lookup avoided by using .bit_length() - 1.
    ub = greedy_ub(rem, rows)
    lb = dual_lb(rem, rows, cols, avail)
    if lb >= ub:
        return ub

    # Also check top-k sum lower bound at root.
    # (revised in lane-3 cycle 103: identical logic, kept for transcript revision)
    rem_cnt = rem.bit_count()
    init_sizes = sorted(((s & rem).bit_count() for s in rows), reverse=True)
    acc = 0
    k_lb = 0
    for sz in init_sizes:
        acc += sz
        k_lb += 1
        if acc >= rem_cnt:
            break
    if k_lb > lb:
        lb = k_lb
    if lb >= ub:
        return ub

    def can_cover(r, av, budget):
        # Unit propagation loop.
        while r:
            if budget <= 0:
                return False

            # Check all uncovered elements: feasibility, units, MRV, packing.
            forced = False
            mrv_cnt = 10**9
            mrv_c = 0
            # Collect (col_deg, col_mask) for disjoint-element packing.
            deg_cols = []
            t = r
            while t:
                b = t & -t
                t ^= b
                c = cols[b.bit_length() - 1] & av
                if not c:
                    return False
                if not (c & (c - 1)):
                    # Forced unit set!
                    j = c.bit_length() - 1
                    r &= ~rows[j]
                    av ^= c
                    budget -= 1
                    if not r:
                        return budget >= 0
                    if budget <= 0:
                        return False
                    forced = True
                    break
                dc = c.bit_count()
                if dc < mrv_cnt:
                    mrv_cnt = dc
                    mrv_c = c
                deg_cols.append((dc, c))

            if forced:
                continue

            # Exact 1-set check.
            if budget == 1:
                cc = mrv_c
                while cc:
                    sb = cc & -cc
                    cc ^= sb
                    if (rows[sb.bit_length() - 1] & r) == r:
                        return True
                return False

            # Exact 2-set check.
            if budget == 2:
                cc = mrv_c
                while cc:
                    sb = cc & -cc
                    cc ^= sb
                    r2 = r & ~rows[sb.bit_length() - 1]
                    if not r2:
                        return True
                    b2 = r2 & -r2
                    c2 = cols[b2.bit_length() - 1] & av & ~sb
                    while c2:
                        sb2 = c2 & -c2
                        c2 ^= sb2
                        if (rows[sb2.bit_length() - 1] & r2) == r2:
                            return True
                return False

            # Disjoint-element packing lower bound (sorted by ascending degree).
            deg_cols.sort(key=lambda x: x[0])
            used = 0
            pack = 0
            for _, c in deg_cols:
                if not (c & used):
                    pack += 1
                    if pack > budget:
                        return False
                    used |= c
            # If packing is tight (pack == budget), every cover of size <= budget
            # MUST pick exactly one set from each packed column, so forbid all others!
            if pack == budget:
                if av != used:
                    av = used
                    # Re-run loop to propagate any newly forced units or infeasibilities.
                    continue

            # Top-budget cover size sum lower bound (also prune empty sets from av).
            r_cnt = r.bit_count()
            sizes = []
            new_av = av
            a = av
            while a:
                sb = a & -a
                a ^= sb
                sz = (rows[sb.bit_length() - 1] & r).bit_count()
                if sz == 0:
                    new_av ^= sb
                else:
                    sizes.append(sz)
            av = new_av
            if not sizes:
                return False
            sizes.sort(reverse=True)
            if len(sizes) <= budget:
                # We can just check if their union covers r (already checked per element).
                return True
            top_sum = sum(sizes[:budget])
            if top_sum < r_cnt:
                return False

            # Branch on MRV element, trying covering sets in descending overlap order.
            cands = []
            cc = mrv_c & av
            while cc:
                sb = cc & -cc
                cc ^= sb
                j = sb.bit_length() - 1
                ov = (rows[j] & r).bit_count()
                cands.append((ov, j, sb))
            cands.sort(reverse=True)

            cur_av = av
            nb = budget - 1
            for _, j, sb in cands:
                if can_cover(r & ~rows[j], cur_av ^ sb, nb):
                    return True
                cur_av ^= sb
            return False

        return budget >= 0

    for budget in range(lb, ub):
        if can_cover(rem, avail, budget):
            return budget
    return ub


def solve_instance(u, sets):
    if u == 0:
        return 0
    rem = (1 << u) - 1
    picked, rem, cur = reduce_global(rem, sets)
    if picked == -1:
        return -1
    if not rem:
        return picked

    total = picked
    comps = split_components(rem, cur)
    for comp_e, comp_s in comps:
        c_rem, rows, cols, avail = build_compact(comp_e, comp_s)
        total += solve_component(c_rem, rows, cols, avail)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        raise RuntimeError("No .in file found")

    with open(os.path.join(in_dir, in_name), "rb") as f:
        toks = list(map(int, f.read().split()))

    t = toks[0]
    idx = 1
    out = []
    for _ in range(t):
        u = toks[idx]
        m = toks[idx + 1]
        idx += 2
        sets = []
        for _ in range(m):
            k = toks[idx]
            idx += 1
            mask = 0
            end = idx + k
            for j in range(idx, end):
                mask |= 1 << toks[j]
            idx = end
            if mask:
                sets.append(mask)
        out.append(str(solve_instance(u, sets)))

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, in_name[:-3] + ".out")
    with open(out_path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
