How to find mojibake and encoding errors in scraped or exported data
====================================================================

.. image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Open in Colab
   :target: https://colab.research.google.com/github/brightertiger/pygarble/blob/main/examples/notebooks/find-mojibake-encoding-errors-python.ipynb

Text decoded with the wrong encoding shows up as ``CafÃ©`` instead of
``Café``. This page finds those rows in a table with pygarble, shows which
check fired, and repairs the rows that can be repaired.

.. code-block:: bash

   pip install pygarble pandas

Sample data
-----------

The names below are damaged on purpose: UTF-8 bytes read as Latin-1 (first
three) or as cp1252 (next three), plus one clean row and one control character.

.. code-block:: python

   import pandas as pd

   good = ["Café Rouge – Paris", "Crème brûlée", "Müller & Söhne GmbH",
           "São Paulo", "Price: €25", "“Quoted” text — dash", "Plain ASCII row"]
   names = [good[0].encode("utf-8").decode("latin-1"),
            good[1].encode("utf-8").decode("latin-1"),
            good[2].encode("utf-8").decode("latin-1"),
            good[3].encode("utf-8").decode("cp1252", errors="replace"),
            good[4].encode("utf-8").decode("cp1252", errors="replace"),
            good[5].encode("utf-8").decode("cp1252", errors="replace"),
            good[6],
            "Clean cafe row", "hello\x00world"]
   df = pd.DataFrame({"id": range(1, len(names) + 1), "name": names})

Find the damaged rows
---------------------

The ``corruption`` profile checks for encoding and control-character damage
only. It does not judge whether the text is plausible English, so it does not
penalise names or other languages.

.. code-block:: python
   :class: continued

   from pygarble import EnsembleDetector

   detector = EnsembleDetector(profile="corruption")
   df["damaged"] = detector.predict(df["name"].tolist())
   df["score"] = [round(s, 2) for s in detector.score(df["name"].tolist())]
   print(df.assign(name=df["name"].map(repr)))  # repr shows invisible characters

.. code-block:: text

      id                           name  damaged  score
   0   1  'CafÃ© Rouge â\x80\x93 Paris'     True   1.00
   1   2              'CrÃ¨me brÃ»lÃ©e'     True   1.00
   2   3        'MÃ¼ller & SÃ¶hne GmbH'     True   0.95
   3   4                   'SÃ£o Paulo'     True   1.00
   4   5                 'Price: â‚¬25'     True   0.83
   5   6   'â€œQuotedâ€� text â€” dash'     True   1.00
   6   7              'Plain ASCII row'    False   0.00
   7   8               'Clean cafe row'    False   0.00
   8   9               'hello\x00world'     True   0.90

See which check fired
---------------------

``analyze`` lists each check's score, so you can tell mojibake from a stray
control character.

.. code-block:: python
   :class: continued

   for text in df.loc[df["damaged"], "name"]:
       result = detector.analyze(text)
       fired = [s.strategy for s in result.signals if s.score > 0]
       print(repr(text), fired)

.. code-block:: text

   'CafÃ© Rouge â\x80\x93 Paris' ['mojibake', 'control_characters']
   'CrÃ¨me brÃ»lÃ©e' ['mojibake']
   'MÃ¼ller & SÃ¶hne GmbH' ['mojibake']
   'SÃ£o Paulo' ['mojibake']
   'Price: â‚¬25' ['mojibake']
   'â€œQuotedâ€� text â€” dash' ['mojibake', 'control_characters']
   'hello\x00world' ['control_characters']

Repair what can be repaired
---------------------------

pygarble detects damage. It does not repair it. For text damaged by one wrong
decode, undo it by encoding with the wrong codec and decoding as UTF-8. Keep
the original when that fails, then check that the result is clean.

.. code-block:: python
   :class: continued

   def repair(text: str) -> str:
       for wrong in ("latin-1", "cp1252"):
           try:
               return text.encode(wrong).decode("utf-8")
           except (UnicodeEncodeError, UnicodeDecodeError):
               continue
       return text

   df["fixed"] = df["name"].map(repair)
   df["still_damaged"] = detector.predict(df["fixed"].tolist())
   shown = df[df["damaged"]][["name", "fixed", "still_damaged"]]
   print(shown.assign(name=shown["name"].map(repr), fixed=shown["fixed"].map(repr)))

.. code-block:: text

                               name                         fixed  still_damaged
   0  'CafÃ© Rouge â\x80\x93 Paris'          'Café Rouge – Paris'          False
   1              'CrÃ¨me brÃ»lÃ©e'                'Crème brûlée'          False
   2        'MÃ¼ller & SÃ¶hne GmbH'         'Müller & Söhne GmbH'          False
   3                   'SÃ£o Paulo'                   'São Paulo'          False
   4                 'Price: â‚¬25'                  'Price: €25'          False
   5   'â€œQuotedâ€� text â€” dash'  'â€œQuotedâ€� text â€” dash'           True
   8               'hello\x00world'              'hello\x00world'           True

Row 6 cannot be repaired: the decode already replaced bytes with a replacement
character, so the original text is gone. Re-export it from the source with the
right encoding. Row 9 is a control character, not an encoding mix-up.

When this is the wrong tool
---------------------------

pygarble finds selected artifacts. It does not certify that a file has no
encoding problems, and the repair above only fits a single wrong decode. For
example, a replacement character that was itself decoded wrongly
(``ï¿½``) was not flagged when this page was written. If you need
guaranteed detection or automatic repair, work with the bytes and the
declared encoding at the source.

Related pages: :doc:`strategy-guide`, :doc:`examples`,
:doc:`detect-gibberish-python`.
