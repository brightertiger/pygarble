# Build inputs

Pinned inputs of `tools/generate_data.py`, which checks each file against the
SHA-256 in `tools/data_curation.json` and needs no network. They are not part
of the wheel. `tools/cut_sources.py` cut them from the upstream files; run it
again to move to newer versions. All were fetched on 2026-12-23.

## esdb-70-us-gb.txt.xz

English Speller Database (ESDB, formerly SCOWLv2), size 70, American and
British English. The union of two generated word lists, sorted.

- Upstream: `en_US-large.txt` and `en_GB-large.txt` from
  <https://github.com/en-wl/wordlist-diff>, branch `diff`, commit
  `fb126c0b3666c73ee6e2e76a0302c3725cca0ac7`, built from commit
  `92f7c7b7943e0f51d29a267cb5f402d5ed78f28b` of
  <https://github.com/en-wl/wordlist>. The first repository may be rebuilt with
  new commit ids; the second is the source.
- Upstream SHA-256:
  `8bd2f5b9fdb7af57e9ede78c03591f5e8f4918ceac531564f41c950e2a5660b6` (US),
  `d669fe7da3703fcc434fdff05aac5dc614d4f086aabd5eb575178ffde71af83f` (GB).
- Licence: free to use, copy, modify, distribute and sell, provided the
  copyright and permission notice is kept in the documentation. It is in
  `NOTICE`.

## glove-2024-wikigiga.txt.xz

The first 100,000 entries, most frequent first, of the vocabulary of the 2024
GloVe vectors trained on Wikipedia and Gigaword 5. Words only, no vectors.

- Upstream: `glove.2024.wikigiga.300d.zip`, listed at
  <https://github.com/stanfordnlp/GloVe>. Stanford's file server was
  unreachable on 2026-12-23, so this copy is `glove_vocab.txt` from the mirror
  <https://huggingface.co/jsanzolac/glove_2024_wikigiga_300d>, revision
  `af361fab07516bda8f90f319a1afbb87c4835806`. Its first 6,573 entries equal
  those of a second mirror. It has not been compared with Stanford's file.
- Mirror SHA-256:
  `5d94580d6abee390bae1b7359c42efd37da6312ec4090cb0c5c16820ef4c250f`.
- Licence: Stanford makes the vectors available under the Open Data Commons
  Public Domain Dedication and License 1.0. They were trained on Wikipedia
  (CC BY-SA) and on Gigaword 5, which the Linguistic Data Consortium licenses.
