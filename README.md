# Pneumonia CDS — Streamlit Application

Implements the software artefact described in Section 3.7 of the dissertation:
a three-tier Clinical Decision Support (CDS) application combining a trained
MobileNetV2 model, a Grad-CAM explanation module, and a Streamlit front-end.

## Folder structure

This repository contains a nested application folder. The Streamlit app files live
inside the inner `pneumonia_cds_app/` directory.

```
pneumonia_cds_app/
└── pneumonia_cds_app/
    ├── app.py              # Streamlit front-end (Tier 3)
    ├── gradcam.py          # Grad-CAM explanation module (Tier 2)
    ├── preprocessing.py    # Shared image pre-processing (Tier 1, matches training exactly)
    ├── requirements.txt
    ├── .streamlit/
    │   └── config.toml     # basic theming
    └── model/              # <-- put your trained model here (see below)
```

## 1. Add your trained model

Copy your trained model file into a `model/` folder next to `app.py`. Either
format works:

- **HDF5:** `model/mobilenetv2_pneumonia.h5`
- **TF SavedModel folder:** `model/mobilenetv2_pneumonia_savedmodel/`

If your file is named differently or lives elsewhere, set the
`PNEUMONIA_MODEL_PATH` environment variable to its path (see below) instead
of moving it.

> The Grad-CAM module (`gradcam.py`) auto-locates the `Conv_1` layer even if
> it's nested inside a MobileNetV2 submodel, so it should work with the
> model produced by the training notebook without any changes. If you used
> a different backbone or renamed layers, update `DEFAULT_CONV_LAYER_NAME`
> in `gradcam.py`.

## 2. Run locally

```bash
cd pneumonia_cds_app/pneumonia_cds_app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional: point at a model file/folder in a different location
export PNEUMONIA_MODEL_PATH="model/mobilenetv2_pneumonia.h5"   # Windows: set PNEUMONIA_MODEL_PATH=...

streamlit run app.py
```

The app now resolves the default model path relative to `app.py`, so the model file
must be placed in the inner `model/` folder next to `app.py`.

This opens the app at `http://localhost:8501`.

## Troubleshooting

- If Streamlit reports `Model not found` or the wrong file path, verify that you are
  running the app from `pneumonia_cds_app/pneumonia_cds_app` and that the model
  file exists at `model/mobilenetv2_phase2_best.h5` or whatever path you set in
  `PNEUMONIA_MODEL_PATH`.
- On Windows, use `set PNEUMONIA_MODEL_PATH=C:\path\to\model.h5` before launching
  Streamlit if your model is outside the default folder.
- If the app fails during Grad-CAM generation with a layer connection error,
  confirm you are using a MobileNetV2-based model with a `Conv_1` layer or update
  `DEFAULT_CONV_LAYER_NAME` in `gradcam.py`.

## 3. Deploy on Streamlit Community Cloud

1. Push this folder to a **public** (or private, with Streamlit Cloud access
   granted) GitHub repository. Include the `model/` folder — Streamlit Cloud
   deploys directly from the repo, there's no separate file-upload step.
   - If your model file is large (MobileNetV2 `.h5` files are typically
     15–20 MB, which is fine for a normal GitHub push), just commit it
     normally. For files over 100 MB you'll need
     [Git LFS](https://git-lfs.com/).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **New app**, select your repository, branch, and set the main
   file path to `app.py` (adjust if you keep this folder nested inside a
   larger repo, e.g. `pneumonia_cds_app/app.py`).
4. (Optional) Under **Advanced settings → Secrets**, you can set
   `PNEUMONIA_MODEL_PATH` if your model isn't at the default
   `model/mobilenetv2_pneumonia.h5` path.
5. Click **Deploy**. Streamlit Cloud installs `requirements.txt` and starts
   the app; you'll get a public URL like
   `https://<your-app-name>.streamlit.app`, which is what Section 3.7
   refers to as the publicly accessible demonstration/evaluation URL.

## Notes

- `tensorflow-cpu` is used in `requirements.txt` since Streamlit Community
  Cloud has no GPU — this keeps the install smaller and faster than the
  full `tensorflow` package.
- `opencv-python-headless` is used (not `opencv-python`) because Streamlit
  Cloud's containers have no display server; the headless build avoids a
  common `libGL.so.1` deployment error.
- The pre-processing in `preprocessing.py` is intentionally kept identical
  to the training pipeline (resize → RGB → `mobilenet_v2.preprocess_input`)
  so that inference-time results match what was measured during evaluation
  in the notebook.
