import os
import random
import sys


def solve_one(masks, universe_size):
    if universe_size == 0:
        return 0
    full = (1 << universe_size) - 1

    # Drop empties, deduplicate, keep largest sets first.
    uniq = []
    seen = set()
    for m in masks:
        if m and m not in seen:
            seen.add(m)
            uniq.append(m)
    if not uniq:
        return -1
    union = 0
    for m in uniq:
        union |= m
    if union != full:
        return -1

    # Remove dominated sets: a set contained in another can always be
    # swapped for the larger one without changing the cover size.
    uniq.sort(key=lambda x: -x.bit_count())
    sets = []
    for m in uniq:
        dominated = False
        for kept in sets:
            if kept & m == m:
                dominated = True
                break
        if not dominated:
            sets.append(m)

    # Element -> indices of sets containing it.
    elem_sets = [[] for _ in range(universe_size)]
    for idx, m in enumerate(sets):
        bits = m
        while bits:
            lsb = bits & -bits
            elem_sets[lsb.bit_length() - 1].append(idx)
            bits ^= lsb

    def packing_bound(uncovered, limit):
        # Greedily pick elements no two of which share a set; each
        # picked element needs a different set in any cover.
        rem = uncovered
        count = 0
        while rem:
            lsb = rem & -rem
            e = lsb.bit_length() - 1
            count += 1
            if count > limit:
                return count
            forbid = 0
            for idx in elem_sets[e]:
                forbid |= sets[idx]
            rem &= ~forbid
        return count

    def root_packing_bound():
        # Packing that at each step takes the uncovered element with
        # fewest candidate sets; stronger than the low-bit packing
        # used inside the search, and only paid for once per instance.
        rem = full
        count = 0
        while rem:
            best_e = -1
            best_n = 1 << 30
            bits = rem
            while bits:
                lsb = bits & -bits
                e = lsb.bit_length() - 1
                bits ^= lsb
                n = 0
                for idx in elem_sets[e]:
                    if sets[idx] & rem:
                        n += 1
                if n < best_n:
                    best_n = n
                    best_e = e
                    if n <= 1:
                        break
            count += 1
            forbid = 0
            for idx in elem_sets[best_e]:
                forbid |= sets[idx]
            rem &= ~forbid
        return count

    def cleanup(chosen):
        chosen = list(chosen)
        changed = True
        while changed:
            changed = False
            for pick in list(chosen):
                others = 0
                for q in chosen:
                    if q != pick:
                        others |= sets[q]
                if others == full:
                    chosen.remove(pick)
                    changed = True
                    break
        return chosen

    def greedy_run(rng, top):
        uncovered = full
        chosen = []
        while uncovered:
            scored = []
            for idx, m in enumerate(sets):
                g = (m & uncovered).bit_count()
                if g:
                    scored.append((g, idx))
            if not scored:
                return None
            scored.sort(key=lambda t: -t[0])
            if rng is None:
                pick = scored[0][1]
            else:
                pick = rng.choice([idx for _, idx in scored[:top]])
            chosen.append(pick)
            uncovered &= ~sets[pick]
        return cleanup(chosen)

    max_size = max(m.bit_count() for m in sets)
    lower = -(-universe_size // max_size)
    packed = root_packing_bound()
    if packed > lower:
        lower = packed

    first = greedy_run(None, 1)
    if first is None:
        return -1
    upper = len(first)
    if lower >= upper:
        return upper

    # Randomized greedy restarts often shave a set off the deterministic
    # bound; a tighter upper bound removes the largest search levels.
    seed = 0x5EED5EED
    for i, m in enumerate(masks):
        seed = (seed * 1000003 + m + i) & 0xFFFFFFFFFFFFFFFF
    rng = random.Random(seed)
    for _ in range(8):
        if upper <= lower + 1:
            break
        run = greedy_run(rng, 3)
        if run is not None and len(run) < upper:
            upper = len(run)
    if lower >= upper:
        return upper

    # Iterative deepening: test whether a cover of size k exists.
    # memo[uncovered] = largest remaining budget already known to fail.
    memo = {}

    def dfs(uncovered, k):
        if uncovered == 0:
            return True
        if k == 0:
            return False
        prev = memo.get(uncovered)
        if prev is not None and prev >= k:
            return False
        pc = uncovered.bit_count()
        if k == 1:
            for m in sets:
                if m & uncovered == uncovered:
                    return True
            memo[uncovered] = 1
            return False
        # Largest single-set gain bounds how much k sets can cover,
        # and a gain covering everything settles the node at once.
        max_gain = 0
        gains = [0] * len(sets)
        for idx, m in enumerate(sets):
            g = (m & uncovered).bit_count()
            gains[idx] = g
            if g > max_gain:
                max_gain = g
                if g == pc:
                    return True
        if pc > k * max_gain:
            if k > memo.get(uncovered, -1):
                memo[uncovered] = k
            return False
        # The k largest gains must also reach pc (stronger than the
        # max_gain bound when set sizes vary).
        if k < len(gains):
            top = sorted(gains, reverse=True)
            if sum(top[:k]) < pc:
                if k > memo.get(uncovered, -1):
                    memo[uncovered] = k
                return False
        # Every set picked now must cover at least `need` new elements,
        # or the remaining k-1 sets (each at most max_gain) cannot
        # finish.  When k*max_gain is close to pc this is strong.
        need = pc - (k - 1) * max_gain
        # Branch on the uncovered element contained in fewest sets.
        best_candidates = None
        bits = uncovered
        while bits:
            lsb = bits & -bits
            e = lsb.bit_length() - 1
            bits ^= lsb
            cands = elem_sets[e] if need <= 1 else [idx for idx in elem_sets[e] if gains[idx] >= need]
            if best_candidates is None or len(cands) < len(best_candidates):
                best_candidates = cands
                if len(cands) <= 1:
                    break
        if not best_candidates:
            return False
        if len(best_candidates) == 1:
            ok = dfs(uncovered & ~sets[best_candidates[0]], k - 1)
            if not ok and k > memo.get(uncovered, -1):
                memo[uncovered] = k
            return ok

        # Try largest gains first, dropping candidates whose covered
        # part is contained in an earlier (larger-gain) candidate.
        scored = []
        for idx in best_candidates:
            inter = sets[idx] & uncovered
            scored.append((inter.bit_count(), inter, idx))
        scored.sort(key=lambda t: -t[0])
        kept = []
        for gain, inter, idx in scored:
            if any(km & inter == inter for _, km, _ in kept):
                continue
            kept.append((gain, inter, idx))
        for _, inter, _ in kept:
            if dfs(uncovered & ~inter, k - 1):
                return True
        if k > memo.get(uncovered, -1):
            memo[uncovered] = k
        return False

    for k in range(lower, upper):
        if dfs(full, k):
            return k
    return upper


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    in_path = None
    try:
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
        if names:
            in_path = os.path.join(input_dir, names[0])
    except OSError:
        in_path = None

    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()

    tokens = data.split()
    if not tokens:
        return
    pos = 0
    t = int(tokens[pos])
    pos += 1
    answers = []
    for _ in range(t):
        if pos + 1 >= len(tokens):
            break
        universe = int(tokens[pos])
        m_count = int(tokens[pos + 1])
        pos += 2
        masks = []
        for _ in range(m_count):
            k = int(tokens[pos])
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << int(tokens[pos])
                pos += 1
            masks.append(mask)
        answers.append(str(solve_one(masks, universe)))

    out_text = "\n".join(answers)
    if out_text:
        out_text += "\n"
    if in_path is not None:
        base = os.path.basename(in_path)
        out_name = base[:-3] + ".out" if base.endswith(".in") else base + ".out"
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(out_text)
    else:
        sys.stdout.write(out_text)


if __name__ == "__main__":
    main()
