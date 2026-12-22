"""Training pipeline for the pygarble neural gibberish model (see README)."""

import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)

# First-class languages of training and evaluation (SPEC-TRAIN-ADDENDUM 1).
CORE_LANGS = (
    "en es fr de pt it nl ru uk pl tr ar fa he hi bn ta ur zh ja ko th vi id"
).split()


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def _read(path):
    import yaml

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        if not os.path.isabs(parent):
            parent = os.path.join(os.path.dirname(path), parent)
        cfg = _merge(_read(parent), cfg)
    return cfg


def load_config(path, overrides=()):
    """A YAML config; `inherit: OTHER.yaml` deep-merges this file over
    OTHER, and each override `a.b=value` (YAML value) is applied last."""
    import yaml

    path = os.path.abspath(path)
    cfg = _read(path)
    for kv in overrides:
        k, v = kv.split("=", 1)
        *parents, leaf = k.split(".")
        d = cfg
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.safe_load(v)
    cfg["_path"] = path
    return cfg


def resolve(path):
    """A config path relative to training/ (absolute paths unchanged)."""
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def run_dir(cfg, *parts):
    return os.path.join(ROOT, "runs", cfg["name"], *parts)


def data_dir(cfg, *parts):
    return os.path.join(resolve(cfg["data"]["dir"]), *parts)


def cache_key(**parts):
    """Key of a resume cache: a hash of the resolved values that its
    contents depend on, and of nothing else."""
    s = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def base_lang(lang):
    """'es-ES' -> 'es', 'zh_Hant' -> 'zh'; romanised text keeps its script
    tag: 'hi-Latn' -> 'hi-Latn' (reported as its own group)."""
    parts = (lang or "und").replace("_", "-").split("-")
    base = parts[0].lower() or "und"
    if any(p.lower() == "latn" for p in parts[1:]):
        return base + "-Latn"
    return base


def is_reported(lang):
    """Core languages and romanised groups get their own report rows."""
    return lang in CORE_LANGS or lang.endswith("-Latn")
