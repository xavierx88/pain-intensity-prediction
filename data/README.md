# Data Directory

This directory is reserved for local datasets and intermediate outputs.

The BioVid Heat Pain Database is access-controlled and should not be committed
to this repository. Keep raw data under `data/raw/`, prepared local files under
`data/interim/`, and feature tables under `data/processed/`.

Use the manifest helper to create the expected CSV schema:

```powershell
$env:PYTHONPATH = "src"
python scripts/prepare_biovid_manifest.py data/raw/biovid_manifest.csv
```
