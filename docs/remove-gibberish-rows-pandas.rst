How to remove gibberish rows from a pandas DataFrame
====================================================

.. image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Open in Colab
   :target: https://colab.research.google.com/github/brightertiger/pygarble/blob/main/examples/notebooks/remove-gibberish-rows-pandas.ipynb

Survey answers, support tickets and form fields collect keyboard mashing and
random strings. This page flags those rows with pygarble, shows what would be
dropped, and keeps the clean rows. Everything runs locally, with no API calls.

.. code-block:: bash

   pip install pygarble pandas

Sample data
-----------

.. code-block:: python

   import pandas as pd
   from pygarble import EnsembleDetector

   df = pd.DataFrame({
       "ticket_id": range(1001, 1013),
       "subject": [
           "Cannot change billing address", "asdfghjkl",
           "Refund for order 5521", "qwpoeiru zmxncb",
           "App crashes on login", "Invoice PDF is blank",
           "jkl;jkl;jkl;", "Password reset email never arrives",
           "Export to CSV is slow", "xzcvbnm,. qwe",
           "Update my phone number", "Cancel subscription",
       ],
       "comment": [
           "Form will not let me edit it.", "n/a",
           "Charged twice for one order.", "kjhkjhkjhkjh",
           None, "Every page of the PDF is empty.",
           "", "Checked spam, waited an hour.",
           "Takes two minutes for 5,000 rows.", "bkqwzxvjmpl rtfgh",
           "It is in the profile already.", "Before the next renewal, please.",
       ],
   })

Flag the rows
-------------

``predict`` takes a string or a list of strings. It raises ``TypeError`` on
``None`` or NaN, and a pandas column holds those. This helper flags only real
strings and returns ``False`` for the rest.

.. code-block:: python
   :class: continued

   detector = EnsembleDetector()

   def flag_gibberish(series: pd.Series) -> pd.Series:
       """True where the value is a string that looks like gibberish."""
       is_text = series.map(lambda value: isinstance(value, str))
       flags = pd.Series(False, index=series.index)
       if is_text.any():
           flags[is_text] = detector.predict(series[is_text].tolist())
       return flags

   df["subject_junk"] = flag_gibberish(df["subject"])
   df["comment_junk"] = flag_gibberish(df["comment"])
   print(df[["ticket_id", "subject_junk", "comment_junk"]])

.. code-block:: text

       ticket_id  subject_junk  comment_junk
   0        1001         False         False
   1        1002          True         False
   2        1003         False         False
   3        1004          True          True
   4        1005         False         False
   5        1006         False         False
   6        1007          True         False
   7        1008         False         False
   8        1009         False         False
   9        1010          True          True
   10       1011         False         False
   11       1012         False         False

Review, then drop
-----------------

Look at what would be dropped before dropping it. A flagged row is a
heuristic result, not a verdict.

.. code-block:: python
   :class: continued

   junk = df["subject_junk"] | df["comment_junk"]
   print(df.loc[junk, ["subject", "comment"]])

   clean = df.loc[~junk, ["ticket_id", "subject", "comment"]]
   print(len(df), "->", len(clean), "rows")

.. code-block:: text

              subject            comment
   1        asdfghjkl                n/a
   3  qwpoeiru zmxncb       kjhkjhkjhkjh
   6     jkl;jkl;jkl;                   
   9    xzcvbnm,. qwe  bkqwzxvjmpl rtfgh
   12 -> 8 rows

Row 1 is dropped because of its subject. ``n/a``, an empty string and a missing
value are not flagged. They are empty answers rather than gibberish, so handle
them with your own rule.

Review the middle of the range
------------------------------

``score`` gives a number from 0 to 1 (not a probability). Keep the scores
beside the text if you want to review borderline rows instead of dropping
them. See :doc:`calibration` to choose a threshold from labelled rows.

.. code-block:: python
   :class: continued

   df["comment_score"] = [
       detector.score(v) if isinstance(v, str) else None for v in df["comment"]
   ]
   print(df[["comment", "comment_score"]].round(2).head(6))

.. code-block:: text

                              comment  comment_score
   0    Form will not let me edit it.           0.00
   1                              n/a           0.15
   2     Charged twice for one order.           0.00
   3                     kjhkjhkjhkjh           1.00
   4                              NaN            NaN
   5  Every page of the PDF is empty.           0.00

When this is the wrong tool
---------------------------

The default checks are for English. They can flag other languages and personal
names, so use ``GarbleDetector(Strategy.NGRAM_CLASSIFIER)`` for a column in
another language (see :doc:`strategy-guide`). pygarble does not catch every
junk string; ``xk3vq9zlpw7rtm`` passes the default profile. It also does not
find empty, duplicate or off-topic answers.

Related pages: :doc:`detect-gibberish-python`, :doc:`examples`, :doc:`cli`.
