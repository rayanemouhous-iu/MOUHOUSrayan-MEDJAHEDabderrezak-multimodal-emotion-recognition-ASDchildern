# Multimodal Emotion Recognition in Children with ASD

A cleaned and consolidated research code package combining the supplied Google Colab and Kaggle notebooks for multimodal video–audio temporal modelling.

## Project overview

The pipeline combines:
- **Video:** ImageNet-pretrained EfficientNet-B0 features (`40 × 1280` per clip).
- **Audio:** OpenSMILE eGeMAPSv02 low-level descriptors (`40 × 25` per clip).
- **Temporal architectures:** Mamba, Transformer and BiLSTM.
- **Datasets:** RAVDESS for emotion-model training/comparison and SSBD for transfer experiments.
- **Exploratory external test:** a partial zero-shot IEMOCAP run.

The consolidated notebook is:

`notebooks/Multimodal_Emotion_Recognition_Experiment_Report.ipynb`

It includes code entry points, architecture descriptions, the logged metrics, saved figures and methodological caveats. Repeated cells, abandoned code fragments, duplicate diagnostics and failing cells have been removed.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── requirements-mamba.txt
├── .gitignore
├── data/
│   └── README.md
├── docs/
│   └── EXPERIMENTS_AND_RESULTS.md
├── figures/
├── notebooks/
│   └── Multimodal_Emotion_Recognition_Experiment_Report.ipynb
└── src/
    ├── data.py
    ├── engine.py
    ├── feature_extraction.py
    └── models.py
```

## Main recorded results

### RAVDESS — DCA-based model comparison

These results come from the Kaggle comparison experiment in which all three temporal encoders use a common Dual Cross-Attention fusion module. This is a separate fusion design from the final concatenation + Mamba-fusion checkpoint architecture.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Parameters |
|---|---:|---:|---:|---:|---:|
| Mamba + DCA | 0.9722 | 0.9741 | 0.9741 | 0.9739 | 1,189,640 |
| Transformer + DCA | 0.9815 | 0.9831 | 0.9806 | 0.9817 | 2,444,552 |
| LSTM + DCA | 0.9838 | 0.9849 | 0.9849 | 0.9848 | 1,835,528 |

The logged RAVDESS split was 1,512 train / 216 validation / 432 test clips.

### SSBD — RAVDESS-to-SSBD transfer

The principal Mamba result recorded in Kaggle on the 28-sample random stratified SSBD test partition was:

| Metric | Value |
|---|---:|
| Accuracy | 0.9286 |
| Precision (macro) | 0.9444 |
| Recall (macro) | 0.9167 |
| F1 (macro) | 0.9221 |

A separate alternate Mamba fine-tuning run recorded Accuracy `0.8929` and macro-F1 `0.8769`.

The Colab BiLSTM confusion matrix contains 28 test samples. Metrics derived from the displayed matrix are Accuracy `0.7857`, macro-Precision `0.7937`, macro-Recall `0.7750` and macro-F1 `0.7804`.

Kaggle Transformer T1/T2 results are reported separately because they used a 27-sample group-aware test partition:
- T1 Small: Accuracy `0.5556`, macro-F1 `0.4762`.
- T2 Medium: Accuracy `0.4444`, macro-F1 `0.3611`.

These rows should not be ranked directly against results from the 28-sample random split.

### Preliminary IEMOCAP zero-shot evaluation

Only 2,189 of the 5,680 selected utterances were extracted. The logged metrics were Accuracy `0.1594` and macro-F1 `0.1198`. The subset was highly imbalanced, so this is an exploratory result and not a completed external benchmark.

## How to run

1. Clone or download the repository.
2. Install the general dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. For Mamba on a compatible Linux/CUDA environment, follow the platform-specific installation guidance and install the optional dependencies in `requirements-mamba.txt`.
4. Obtain the datasets, precomputed feature archives, RAVDESS scaler file and pretrained checkpoint through their authorized sources. They are not included in this repository.
5. Open the consolidated notebook and edit the path variables in Section 3.
6. Run the data-loading and validation cells first. Then run the relevant model/transfer experiment.

## Required external artifacts

See [`data/README.md`](data/README.md) for expected archive keys and dimensions. In particular, the RAVDESS-to-SSBD transfer protocol expects SSBD features transformed with the RAVDESS-fitted scalers. Do not replace that step with a new scaler fitted on SSBD unless intentionally defining a different experiment.

## Important methodological notes

- SSBD supplies behaviour categories, not clinical emotion annotations. Its scores must not be described as clinical validation of emotion recognition in children with ASD.
- The 28-sample SSBD random split is not group-aware. Related or augmented variants may therefore create an optimistic estimate if they cross partitions.
- A separate 27-sample group-aware split exists in the Kaggle notebook; the supplied results do not include every architecture retrained on that same split.
- The Colab Transformer SSBD output exactly duplicates the Mamba metrics and class report. It is flagged in the notebook and should be rerun before using it as independent comparative evidence.
- A SimCLR experiment selected checkpoints using test-set F1. Its reported score is excluded from the headline results because test data must not drive checkpoint selection.
- The IEMOCAP extraction is incomplete and heavily imbalanced.
- Raw datasets, feature archives, checkpoints, scaler pickles, API tokens and credentials must not be committed to the public repository.

For a detailed discussion of each experiment and its caveats, see [`docs/EXPERIMENTS_AND_RESULTS.md`](docs/EXPERIMENTS_AND_RESULTS.md).
