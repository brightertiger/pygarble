"""The vectorised featuriser equals the reference bucket sets."""

from pygarble_training.linear import buckets
from pygarble_training.ngram_fast import bucket_matrix, lower_bits

TEXTS = [
    "Hello, world! 2024",
    "Привет, как дела?",
    "今天天气很好。明天呢？",
    "ありがとう ござい ます",
    "x² ٣٤ ½ ﬁ İstanbul",
    "\U0001f600 emoji \U0001d518 ok",
    "   \t\n ",
    "",
    "สวัสดีครับ",
    "a" * 2500,
]


def test_bucket_matrix_matches_reference():
    for bits in (12, 24):
        X = bucket_matrix(TEXTS, bits)
        for i, t in enumerate(TEXTS):
            got = X.indices[X.indptr[i] : X.indptr[i + 1]].tolist()
            assert got == buckets(t, bits)
    Y = lower_bits(bucket_matrix(TEXTS, 24), 12)
    for i, t in enumerate(TEXTS):
        assert Y.indices[Y.indptr[i] : Y.indptr[i + 1]].tolist() == buckets(
            t, 12
        )
