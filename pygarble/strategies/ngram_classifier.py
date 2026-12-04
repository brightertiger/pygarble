"""Compatibility pointer to the ngram_classifier strategy module."""

from typing import TYPE_CHECKING

from .._compat import alias_module as _alias_module

if TYPE_CHECKING:
    from ..gibberish.strategies.ngram_classifier import *  # noqa: F401,F403

_alias_module(__name__, "pygarble.gibberish.strategies.ngram_classifier")
