"""Vectorised features of LINEAR-CONTRACT.md for the out-of-core fit
(linear_v3.py): the bucket sets of many texts at once, identical to
linear.buckets (tests/test_ngram_fast.py)."""

import unicodedata

import numpy as np

_CRC = {}


def _crc_tables():
    """The CRC-32 byte table and the digit pattern of the contract."""
    if not _CRC:
        import re

        t = np.zeros(256, np.uint32)
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
            t[i] = c
        digits = "".join(
            re.escape(chr(c)) for c in range(0x110000) if chr(c).isdigit()
        )
        _CRC.update(table=t, digits=re.compile(f"[{digits}]"))
    return _CRC["table"], _CRC["digits"]


def bucket_matrix(texts, bits, ngram_min=1, ngram_max=5, max_chars=2000):
    """`linear.buckets` of every text at once, vectorised: a CSR matrix
    whose row i holds the sorted bucket set of texts[i] (data are ones).
    CRC-32 runs over the UTF-8 bytes of all n-grams of all rows in numpy,
    one byte position at a time (a char's bytes extend the n-gram's CRC
    state, so the n-gram ending at a char is read off after that char)."""
    from scipy import sparse

    table, digit = _crc_tables()
    ts = []
    for text in texts:
        t = unicodedata.normalize("NFKC", text[:max_chars]).lower()
        t = " ".join(digit.sub("0", t).split())
        ts.append(" " + t + " " if t else "")
    n_rows = len(ts)
    lens = np.fromiter((len(t) for t in ts), np.int64, n_rows)
    n = int(lens.sum())
    shape = (n_rows, 1 << bits)
    if n == 0:
        return sparse.csr_matrix(shape, dtype=np.float32)
    c = np.frombuffer("".join(ts).encode("utf-32-le", "surrogatepass"), "<u4")
    one, two, three = c < 0x80, c < 0x800, c < 0x10000
    pad = ngram_max
    L = np.zeros(n + pad, np.uint8)
    L[:n] = np.where(one, 1, np.where(two, 2, np.where(three, 3, 4)))
    B = np.zeros((4, n + pad), np.uint8)
    B[0, :n] = np.where(
        one,
        c,
        np.where(
            two,
            0xC0 | (c >> 6),
            np.where(three, 0xE0 | (c >> 12), 0xF0 | (c >> 18)),
        ),
    )
    B[1, :n] = np.where(
        two,
        0x80 | (c & 0x3F),
        np.where(three, 0x80 | ((c >> 6) & 0x3F), 0x80 | ((c >> 12) & 0x3F)),
    )
    B[2, :n] = np.where(three, 0x80 | (c & 0x3F), 0x80 | ((c >> 6) & 0x3F))
    B[3, :n] = 0x80 | (c & 0x3F)
    del c, one, two, three
    row = np.repeat(np.arange(n_rows, dtype=np.int32), lens)
    room = np.repeat(np.cumsum(lens), lens) - np.arange(n)  # chars from i on
    state = np.full(n, 0xFFFFFFFF, np.uint32)
    mask = np.uint32((1 << bits) - 1)
    rows, cols = [], []
    for k in range(ngram_max):  # the char at offset k of every n-gram start
        # first byte: every start (a start whose char k is padding begins
        # no valid n-gram of this or a greater length, so its state is moot)
        state = table[(state ^ B[0, k : k + n]) & 0xFF] ^ (state >> 8)
        Lk = L[k : k + n]
        sel = np.flatnonzero(Lk > 1)
        for j in range(1, 4):  # further bytes: only the starts that have them
            if j > 1:
                sel = sel[Lk[sel] > j]
            if not len(sel):
                break
            s = state[sel]
            state[sel] = table[(s ^ B[j, sel + k]) & 0xFF] ^ (s >> 8)
        if k + 1 >= ngram_min:
            ok = room >= k + 1
            rows.append(row[ok])
            cols.append(((~state[ok]) & mask).astype(np.int32))
    r, col = np.concatenate(rows), np.concatenate(cols)
    X = sparse.csr_matrix((np.ones(len(r), np.float32), (r, col)), shape)
    X.sum_duplicates()
    X.data[:] = 1
    return X


def lower_bits(X, bits):
    """The bucket sets of X (from bucket_matrix at more bits) at `bits`:
    the low bits of each bucket, merged where they now coincide."""
    from scipy import sparse

    idx = X.indices & np.int32((1 << bits) - 1)
    Y = sparse.csr_matrix(
        (np.ones(len(idx), np.float32), idx, X.indptr.copy()),
        (X.shape[0], 1 << bits),
    )
    Y.sum_duplicates()
    Y.data[:] = 1
    return Y
