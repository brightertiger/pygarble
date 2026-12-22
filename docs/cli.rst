Command-line interface
======================

The ``pygarble`` command (also ``python -m pygarble``) has four
subcommands: ``check``, ``score``, ``analyze`` and ``calibrate``. It reads
UTF-8, one text per line; invalid UTF-8 is replaced with U+FFFD. A byte order
mark at the start of a file, stdin or an ``--allowlist`` file is dropped.

Check lines from stdin or files
-------------------------------

.. code-block:: console

   $ printf 'hello world\nasdfghjkl\n' | pygarble check
   clean	hello world
   garbled	asdfghjkl
   $ echo $?
   1

Exit code 0 means nothing was flagged, 1 means at least one line was, 2
means a usage, input or unexpected error. Blank lines print ``insufficient``. Pass file
names to read files instead of stdin, where ``-`` means stdin, or pass
``-t TEXT`` one or more times to evaluate literal texts. Combining ``-t``
with file inputs is a usage error.

Scores and full analyses
------------------------

.. code-block:: console

   $ pygarble score -t "please review qxzjkwpvm"
   0.9974	please review qxzjkwpvm
   $ pygarble analyze -t "please review qxzjkwpvm"
   {"text": "please review qxzjkwpvm", "garbled": true, "score": 0.9973843610362856, "status": "garbled", ...}

``analyze`` prints one JSON object per input with the decision, score,
status, profile, spans and per-strategy signals. Long JSON lines are
shortened with ``...`` on this page.

Options shared by ``check``, ``score`` and ``analyze``
------------------------------------------------------

``--profile NAME`` or ``--strategy NAME``, ``--threshold FLOAT``,
``--allowlist FILE`` (one entry per line, ``#`` comments), ``--format
text|tsv|jsonl`` and ``--field NAME`` for JSON-lines input, which echoes
each object with a ``pygarble`` key added. With a learned strategy
(``--strategy neural``, ``ngram_classifier`` or ``subword_classifier``),
``--model NAME|DIR`` picks the model (see :doc:`strategy-guide`).

``--field`` always prints JSON lines, so combining it with ``--format tsv``
or ``--format text`` is a usage error. An existing ``pygarble`` key is
replaced only when it is an earlier pygarble result; otherwise that line is
reported as an error.

.. code-block:: console

   $ pygarble check --format tsv -t "hello world" -t asdfghjkl
   0	0.0680	clean	hello world
   1	1.0000	garbled	asdfghjkl
   $ printf '{"id":1,"msg":"hello"}\n' | pygarble check --field msg
   {"id": 1, "msg": "hello", "pygarble": {"garbled": false, "score": 0.0566261612139897, "status": "clean", ...}}

The TSV columns are the decision as ``1`` or ``0``, the score, the status
and the text.

Text and TSV rows keep one input text on one line, even for readers that
split like ``str.splitlines()``: a tab or line break inside the text is
printed as a Python escape (``\t``, ``\n``, ``\r``, ``\x0b``, ``\x0c``,
``\x1c``, ``\x1d``, ``\x1e``, ``\x85``, ``\u2028``, ``\u2029``).
Backslashes are not escaped, so that column cannot be decoded back exactly;
use ``--format jsonl`` when the text must round-trip.

Calibrate a threshold
---------------------

``calibrate`` reads one garbled sample per line from ``--garbled`` and one
clean sample per line from ``--clean``, prints precision, recall, F1 and
false-positive rate at every observed score, and recommends a threshold.
``--max-fpr 0.01`` caps the false-positive rate instead of maximising F1;
it implies ``--objective max_fpr`` and is rejected with ``--objective f1``.
Text output starts with the objective in use.

.. code-block:: console

   $ printf 'qxzjkwpv bnmqwer\nasdfghjkl\nzzkqxv wqpt\n' > bad.txt
   $ printf 'hello world\nplease send the invoice\nthe meeting moved to friday\n' > good.txt
   $ pygarble calibrate --garbled bad.txt --clean good.txt
   objective: f1
   threshold	precision	recall	f1	fpr
   0.0000	0.500	1.000	0.667	1.000
   0.0435	0.500	1.000	0.667	1.000
   0.0477	0.600	1.000	0.750	0.667
   0.0680	0.750	1.000	0.857	0.333
   1.0000	1.000	1.000	1.000	0.000
   recommended threshold: 0.5340 (f1=1.000, fpr=0.000)

Pass the recommended value back with ``--threshold``. See
:doc:`calibration` for the Python API.
