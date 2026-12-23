How to reject gibberish user input before it reaches an LLM
===========================================================

.. image:: https://colab.research.google.com/assets/colab-badge.svg
   :alt: Open in Colab
   :target: https://colab.research.google.com/github/brightertiger/pygarble/blob/main/examples/notebooks/validate-user-input-before-llm-gibberish.ipynb

A chat box or form that feeds an LLM gets keyboard mashing and empty
submissions, and each one costs a request. This page adds a local check that
rejects them first. It makes no network calls.

.. code-block:: bash

   pip install pygarble pydantic

A plain validation function
---------------------------

The function returns a message for the user, or ``None`` when the prompt can
go on. It checks length before gibberish, because a very long text is not worth
scoring.

.. code-block:: python

   from typing import Optional
   from pygarble import EnsembleDetector

   detector = EnsembleDetector()
   MAX_CHARS = 4000

   def check_prompt(text: str) -> Optional[str]:
       """Return a message for the user, or None when the prompt can go on."""
       if not text.strip():
           return "Please type a question."
       if len(text) > MAX_CHARS:
           return f"Please keep it under {MAX_CHARS} characters."
       if detector.predict(text):
           return "That does not look like a real message. Please rephrase it."
       return None

   prompts = [
       "Summarise this contract clause in two sentences.",
       "asdfghjkl qwerty zxcv",
       "   ",
       "How do I fix ECONNREFUSED 127.0.0.1:5432 on docker compose?",
       "def add(a, b):\n    return a + b",
       "kjhkjhkjhkjh",
   ]
   for prompt in prompts:
       print(repr(prompt[:45]), "->", check_prompt(prompt))

.. code-block:: text

   'Summarise this contract clause in two sentenc' -> None
   'asdfghjkl qwerty zxcv' -> That does not look like a real message. Please rephrase it.
   '   ' -> Please type a question.
   'How do I fix ECONNREFUSED 127.0.0.1:5432 on d' -> None
   'def add(a, b):\n    return a + b' -> None
   'kjhkjhkjhkjh' -> That does not look like a real message. Please rephrase it.

A short code snippet and an error message with a port number both pass.

Put it in front of the model call
---------------------------------

``send_to_llm`` is a stub. Replace it with your client. When the check fails,
no request is made.

.. code-block:: python
   :class: continued

   def send_to_llm(prompt: str) -> str:
       return f"(model reply to: {prompt})"

   def ask(prompt: str) -> str:
       problem = check_prompt(prompt)
       if problem:
           return problem  # no request is made
       return send_to_llm(prompt)

   print(ask("What is the capital of France?"))
   print(ask("jkl;jkl;jkl; qwpoeiru"))

.. code-block:: text

   (model reply to: What is the capital of France?)
   That does not look like a real message. Please rephrase it.

As a pydantic validator
-----------------------

The same function becomes a field validator, so a request model rejects junk
when it is parsed. In a web framework that uses pydantic models, this turns
into a validation error for the client.

.. code-block:: python
   :class: continued

   from pydantic import BaseModel, ValidationError, field_validator

   class ChatRequest(BaseModel):
       prompt: str

       @field_validator("prompt")
       @classmethod
       def prompt_is_real_text(cls, value: str) -> str:
           problem = check_prompt(value)
           if problem:
               raise ValueError(problem)
           return value

   print(ChatRequest(prompt="What is the capital of France?"))
   try:
       ChatRequest(prompt="asdfghjkl qwerty zxcv")
   except ValidationError as error:
       print(error.errors()[0]["msg"])

.. code-block:: text

   prompt='What is the capital of France?'
   Value error, That does not look like a real message. Please rephrase it.

When this is the wrong tool
---------------------------

The default checks are for English, so they can reject real input in other
languages. Here is what they did with three inputs that are not plain English
prose:

.. code-block:: python
   :class: continued

   samples = [
       "Bonjour, pouvez-vous résumer ce document ?",
       "नमस्ते, इसका सारांश दीजिए",
       "3f2b8c1e-9d4a-4e57-8b21-6c0f5a7d9e13",
   ]
   for text in samples:
       print(repr(text), detector.predict(text))

.. code-block:: text

   'Bonjour, pouvez-vous résumer ce document ?' False
   'नमस्ते, इसका सारांश दीजिए' True
   '3f2b8c1e-9d4a-4e57-8b21-6c0f5a7d9e13' False

The Hindi sentence is rejected, and an identifier such as a UUID passes because
its shape is recognised. For multilingual input use ``GarbleDetector(Strategy.NGRAM_CLASSIFIER)``
(see :doc:`strategy-guide`). This check does not judge whether a prompt is safe,
on topic or an injection attempt.

Related pages: :doc:`detect-gibberish-python`, :doc:`examples`,
:doc:`calibration`.
