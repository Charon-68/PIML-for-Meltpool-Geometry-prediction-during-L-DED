# Deploying the Melt Pool Predictor (branch `web`)

**Platform: Streamlit Community Cloud.**
- **Free and Python-native:** it runs the model process as is.
- **Private:** apps from a private GitHub repo are private by default and shared only with invited viewers.
- **Why not Vercel:** Vercel's Python functions have a 250 MB size limit, and PyTorch alone exceeds it.

## Steps

1. **Repo must stay private.** The app ships the trained model bundle (`deploy/bundle/`).
2. **Create the app:**
   1. Go to https://share.streamlit.io and sign in with GitHub.
   2. Choose **Create app**, then the repo, branch **`web`**, and main file **`streamlit_app.py`**.
   3. Under Advanced settings, set Python 3.12.
3. **Install:** dependencies come from `requirements.txt` (CPU-only torch, versions pinned to the environment that pickled the bundle). The first build takes a few minutes.
4. **Share:** under App settings → Sharing, keep it private and invite the team or evaluators by email.

## Local run

```bash
uv run streamlit run streamlit_app.py      # Streamlit UI (what gets deployed)
uv run python app/server.py                # Flask UI + JSON/CSV API (local alternative)
```

## Updating the model

1. On `main`, rebuild the bundle:
   ```bash
   uv run python scripts/export_model.py --config configs/lab.json --name model_bundle
   ```
2. Copy `runs/<ts>_model_bundle/bundle/*` into `deploy/bundle/` on this branch.
3. Update `PROVENANCE.txt`, then commit (`git add -f deploy/bundle/hybrid.pt`).

Keep scikit-learn and torch versions in `requirements.txt` equal to the ones used for the export, because the bundle is pickled.
