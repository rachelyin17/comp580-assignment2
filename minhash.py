"""MinHash + LSH for similarity search (three-word shingles, 128 hash functions).

The MinHash logic is implemented here by hand; hashlib is used only to map a
shingle to a stable 64-bit integer.
"""
import hashlib
import random
import re

NUM_PERM = 128
SHINGLE_SIZE = 3
NUM_BANDS = 32                  # 32 bands x 4 rows = 128
SEED = 1
PRIME = (1 << 61) - 1           # Mersenne prime for universal hashing
MAX_HASH = (1 << 32) - 1        # signatures are kept in 32 bits
# Identifiers such as "E-1100", "v2.3.1", "db_host" stay one token.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.:/][a-z0-9]+)*")


def make_hash_params(num_perm=NUM_PERM, seed=SEED):
    """(a, b) pairs for the hash functions h_i(x) = (a_i * x + b_i) mod p."""
    rng = random.Random(seed)
    params = []
    for _ in range(num_perm):
        a = rng.randrange(1, PRIME)
        b = rng.randrange(0, PRIME)
        params.append((a, b))
    return params


HASH_PARAMS = make_hash_params()


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def shingles(text, k=SHINGLE_SIZE):
    """Set of k-word shingles. Texts shorter than k words form one shingle."""
    tokens = tokenize(text)
    result = set()
    if len(tokens) == 0:
        return result
    if len(tokens) < k:
        result.add(" ".join(tokens))
        return result
    for i in range(len(tokens) - k + 1):
        result.add(" ".join(tokens[i:i + k]))
    return result


def base_hash(shingle):
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")


def signature(text, params=HASH_PARAMS):
    """MinHash signature: for each hash function, the minimum over all shingles."""
    # Hash every shingle to an integer once.
    xs = []
    for s in shingles(text):
        xs.append(base_hash(s))

    # For each hash function, keep the minimum value over all shingles.
    # With no shingles every value stays at MAX_HASH.
    sig = []
    for a, b in params:
        min_val = MAX_HASH
        for x in xs:
            h = ((a * x + b) % PRIME) & MAX_HASH
            if h < min_val:
                min_val = h
        sig.append(min_val)
    return tuple(sig)


def estimate_jaccard(sig_a, sig_b):
    """Fraction of matching components, an unbiased estimate of J(A, B)."""
    matches = 0
    for i in range(len(sig_a)):
        if sig_a[i] == sig_b[i]:
            matches += 1
    return matches / len(sig_a)


def exact_jaccard(text_a, text_b):
    a = shingles(text_a)
    b = shingles(text_b)
    union = a | b
    if len(union) == 0:
        return 1.0
    return len(a & b) / len(union)


# LSH: two signatures become candidates if any band matches exactly.
# With b bands of r rows, a pair with similarity s collides with probability
# 1 - (1 - s^r)^b. 32 bands x 4 rows puts the threshold near
# (1/32)^(1/4) = 0.42, so it favours recall. Candidates are re-ranked by
# estimated similarity in lsh_query.

def new_index(num_bands=NUM_BANDS):
    """An empty LSH index as a plain dict."""
    buckets = []
    for _ in range(num_bands):
        buckets.append({})
    return {"buckets": buckets, "signatures": {}}


def band_keys(sig, num_bands):
    rows = len(sig) // num_bands
    keys = []
    for i in range(num_bands):
        keys.append(tuple(sig[i * rows:(i + 1) * rows]))
    return keys


def lsh_add(index, key, sig):
    index["signatures"][key] = sig
    buckets = index["buckets"]
    for bucket, band in zip(buckets, band_keys(sig, len(buckets))):
        bucket.setdefault(band, set()).add(key)


def lsh_candidates(index, sig):
    buckets = index["buckets"]
    found = set()
    for bucket, band in zip(buckets, band_keys(sig, len(buckets))):
        found |= bucket.get(band, set())
    return found


def lsh_query(index, sig, min_sim=0.0, exclude=()):
    """[(key, estimated_similarity)] for LSH candidates, best first."""
    sigs = index["signatures"]
    results = []
    for key in lsh_candidates(index, sig):
        if key in exclude:
            continue
        sim = estimate_jaccard(sig, sigs[key])
        if sim >= min_sim:
            results.append((key, sim))
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results
