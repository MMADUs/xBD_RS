# xBD Streamlit demo

Run the app from the repository root using the same environment used for
training and evaluation:

```powershell
python -m streamlit run streamlit/app.py
```

The app loads the best localization and damage checkpoints under `.output`,
along with the optimized localization threshold. Model construction is fully
offline; the checkpoint files must already exist.

Inputs must be an aligned pre/post RGB pair with dimensions `1024 x 1024`.
Test-time augmentation is disabled by default because it performs eight model
passes per stage.
