# SPECTRE Streamlit app

An interactive summary of SPECTRE, a molecular-identification project for the
Enveda CASMI 2026 Kaggle competition. The app holds summary figures and
equations only: no competition data, no spectra and no model weights.

## Run it on your laptop

In PowerShell, from this folder:

```powershell
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Before you publish

Open `app.py` and edit the block at the top:

- `FINAL`: the final private score, final rank, and the two late public scores.
  Anything left as `None` shows "to be added".
- `WRAP_UP_URL`: a link to the written report, if you publish one.

## Get a public link (Streamlit Community Cloud)

1. Put `app.py`, `requirements.txt` and this README in a public GitHub repository.
2. Go to share.streamlit.io and sign in with GitHub.
3. Choose "Create app", pick the repository, and set the main file to `app.py`.
4. Deploy. The link it gives you is the one to post.

## Credits

The neural judges are published models by other researchers (Tufts University
and MIT); see the Credits page in the app. Competition data is used under the
competition rules and is not redistributed.
