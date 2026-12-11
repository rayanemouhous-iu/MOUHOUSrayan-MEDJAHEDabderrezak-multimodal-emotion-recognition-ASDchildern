# Data and model artifacts

The datasets, feature archives, scaler pickle and pretrained checkpoints are intentionally
not bundled in this repository. They may be subject to access terms and can be large.

Expected feature archives:

- `ravdess_ready_full.npz`
  - `X_video`: `(2160, 40, 1280)`
  - `X_audio`: `(2160, 40, 25)`
  - `y`: `(2160,)`
  - optional `actors`
- `SSBD_features_ravdess_scaled.npz`
  - `X_video`: `(183, 40, 1280)`
  - `X_audio`: `(183, 40, 25)`
  - `y`: `(183,)` or one-hot `Y`
- `scalers_ravdess_full.pkl`
  - dictionary with keys `sv` (video scaler) and `sa` (audio scaler)
- Mamba RAVDESS checkpoint used by the SSBD transfer notebook.

Put these files in a private dataset storage location, then update the paths in the notebook.
Do not commit raw video/audio files, feature arrays, model weights, access credentials or private
dataset links to this repository.
