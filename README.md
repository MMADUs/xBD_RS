# XBDSeg

```powershell
python -m pip install -e .
python main.py --stage all
```

Training uses independent defaults for the two stages:

- `config/default_localization.json`
- `config/default_segmentation.json`

Select custom files with `--localization-config` and
`--segmentation-config`. Command-line overrides are stage-prefixed so they do
not leak across stages:

```powershell
python main.py --stage all --localization-lr 0.001 --segmentation-lr 0.0001
python main.py --print-config
```

Use `--test` to train against deterministic subsets of at most 100 training
and 100 validation samples per stage. Test artifacts are written under an
`_test` experiment directory so they cannot overwrite full-training outputs:

```powershell
python main.py --stage all --test
```
