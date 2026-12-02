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
and 100 validation samples per stage:

```powershell
python main.py --stage all --test
```

Model presets are available under `config/hparam`:

```powershell
python main.py --stage all --localization-config config/hparam/deeplabv3p_localization.json --segmentation-config config/hparam/deeplabv3p_segmentation.json

python main.py --stage all --localization-config config/hparam/segformer_localization.json --segmentation-config config/hparam/segformer_segmentation.json

python main.py --stage all --localization-config config/hparam/dino_v2_localization.json --segmentation-config config/hparam/dino_v2_segmentation.json
```
