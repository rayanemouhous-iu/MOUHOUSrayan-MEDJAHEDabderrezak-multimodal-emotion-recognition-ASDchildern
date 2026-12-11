# Experimental setup and results

## 1. Data preparation

The notebooks use pre-extracted multimodal sequences. Each sample is represented by 40 temporal steps:
- Visual features: 1,280 dimensions per time step, obtained with EfficientNet-B0.
- Acoustic features: 25 dimensions per time step, obtained with OpenSMILE eGeMAPSv02.

RAVDESS contains 2,160 clips with eight emotion labels. SSBD contains 183 clips distributed across three target categories: Positive excitement, Negative distress and Soothing self-regulation. The latter are project-defined mappings of behaviour categories; they are not clinical emotion labels.

## 2. Model architectures

### Mamba checkpoint architecture
The checkpoint-compatible architecture projects video and audio to 192 dimensions, processes each modality with a separate Mamba block, concatenates the representations to 384 dimensions, applies a Mamba fusion block, normalizes and temporally averages the sequence, then uses a classifier.

### Transformer
The Transformer architecture includes separate video and audio branches, learned positional encodings, a Transformer fusion encoder and a final classifier.

### BiLSTM
The Colab BiLSTM uses one bidirectional LSTM branch per modality, concatenates both outputs, applies a bidirectional fusion LSTM, performs temporal mean pooling and classifies the resulting representation.

### DCA comparison experiment
A distinct Kaggle experiment uses Mamba, Transformer or LSTM temporal blocks with a shared Dual Cross-Attention fusion module. This should be identified separately from the final concatenation-plus-Mamba-fusion architecture.

## 3. RAVDESS comparison results

The Kaggle comparison used 1,512 train, 216 validation and 432 test examples. The recorded results were:

| Model | Accuracy | Precision macro | Recall macro | F1 macro | Parameters | Time (min) |
|---|---:|---:|---:|---:|---:|---:|
| Mamba + DCA | 0.9722 | 0.9741 | 0.9741 | 0.9739 | 1,189,640 | 0.6908 |
| Transformer + DCA | 0.9815 | 0.9831 | 0.9806 | 0.9817 | 2,444,552 | 0.7941 |
| LSTM + DCA | 0.9838 | 0.9849 | 0.9849 | 0.9848 | 1,835,528 | 0.9229 |

The figures saved from the original Kaggle notebook are in `figures/ravdess_dca_*.png`.

## 4. SSBD transfer results

### Mamba — principal recorded run
The main recorded Mamba transfer result was measured on 28 random stratified test clips (class support: 8, 10 and 10):
- Accuracy: 0.9286
- Macro-Precision: 0.9444
- Macro-Recall: 0.9167
- Macro-F1: 0.9221

The confusion matrix was:
```text
[[ 6, 2, 0],
 [ 0,10, 0],
 [ 0, 0,10]]
```

A later alternate fine-tuning configuration recorded:
- Accuracy: 0.8929
- Macro-Precision: 0.9141
- Macro-Recall: 0.8750
- Macro-F1: 0.8769

This second run is not averaged with the principal run.

### BiLSTM — metrics derived from the displayed confusion matrix
The Colab confusion matrix contained:
```text
[[5, 3, 0],
 [2, 8, 0],
 [0, 1, 9]]
```
The derived metrics are Accuracy 0.7857, Macro-Precision 0.7937, Macro-Recall 0.7750 and Macro-F1 0.7804. These values are calculated from the matrix because the notebook only printed the sample counts and displayed the figure.

### Transformer — group-aware split
The Kaggle notebook records a 129/27/27 group-aware split. T1 Small recorded Accuracy 0.5556 and Macro-F1 0.4762; T2 Medium recorded Accuracy 0.4444 and Macro-F1 0.3611. The supplied output does not show Mamba and BiLSTM re-trained and evaluated on this exact group-aware split, so a direct ranking is not justified.

The Colab Transformer SSBD output prints the exact same metrics and class-wise report as the Mamba output. This is flagged as requiring verification rather than treated as a distinct verified model result.

## 5. Preliminary IEMOCAP experiment

The Kaggle notebook records a zero-shot IEMOCAP run using 2,189 extracted utterances out of 5,680 selected items. The class counts in the saved subset were:
- Neutral: 754
- Happy: 607
- Sad: 398
- Angry: 366
- Fearful: 21
- Disgust: 1
- Surprised: 42
- Calm: 0

The recorded zero-shot metrics were Accuracy 0.1594, Macro-Precision 0.1778, Macro-Recall 0.1330 and Macro-F1 0.1198. This is an incomplete and strongly imbalanced subset, not a completed external benchmark.

## 6. Audit decisions and excluded material

The consolidation removed:
- duplicate environment checks and repeated archive inspections;
- failed cells and stale notebook fragments;
- repeated plotting code for the same metrics;
- local SSBD standardization steps that do not match the stated RAVDESS-scaler transfer protocol;
- the SimCLR run whose best checkpoint was selected using test-set F1.

The latter matters because selecting a model using the test set compromises the independence of the final evaluation.

## 7. Recommendations for a stronger final benchmark

1. Rebuild one group-aware SSBD split and use it for all architectures.
2. Train each architecture from the same training/validation partitions and evaluate each on the same held-out test partition.
3. Save the split indices and seed with the results.
4. Use validation macro-F1 for early stopping and checkpoint selection; run the test evaluation once at the end.
5. Repeat with multiple random seeds and report mean and standard deviation.
6. Keep behavioural classification claims distinct from clinical emotion-recognition claims.
