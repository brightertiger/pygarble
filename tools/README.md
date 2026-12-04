# Repository tools

Scripts that maintain the package and its documentation. Run them from the
repository root:

```bash
python tools/update_strategy_docs.py --check
python tools/generate_data.py --check
python tools/check_discovery.py docs/_build/html
```

`data_curation.json` pins the word-frequency source, its checksum and curated
changes. `generate_data.py --source PATH --check` supports an offline source.
The generated package tables in `pygarble/data/` name this directory in their
headers.
