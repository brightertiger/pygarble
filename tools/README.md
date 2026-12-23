# Repository tools

Scripts that maintain the package and its documentation. Run them from the
repository root:

```bash
python tools/update_strategy_docs.py --check
python tools/generate_data.py --check
python tools/check_discovery.py docs/_build/html
```

`sources/` holds the pinned inputs of `generate_data.py`; its README gives their
origin and licences. `data_curation.json` holds their checksums, the cut-offs
and the curated words. `cut_sources.py` cuts the inputs again from newer
upstream files.
The generated package tables in `pygarble/data/` name this directory in their
headers.
