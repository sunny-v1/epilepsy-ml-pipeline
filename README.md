# Epilepsy ML Pipeline

Production-ready machine learning pipeline accompanying **The Use of Machine Learning in Predicting Neurological Disorders for Epilepsy** (Vaish, IJFMR 2024). See [papers/](papers/) for the full publication PDF.

The codebase covers dataset loading, EEG filtering and artifact handling, signal and tabular feature extraction, classical (`scikit-learn`) and deep (`PyTorch`) models, stratified cross-validation, medical classification metrics, and visualization.

## Data

`load_epileptic_seizure()` loads the UCI Epileptic Seizure Recognition dataset from `data/epileptic_seizure.csv` if present, otherwise fetches it from OpenML (requires the `extras` optional group). The `data/` folder is git-ignored. When offline without a local CSV, the pipeline falls back to bundled UCI benchmark datasets (`breast_cancer`, `wine`, `iris`, `digits`) via `load_public_dataset()`.

## Project Layout

```text
.
├── src/
│   ├── cli.py                      # CLI entrypoint (`epilepsy-pipeline`)
│   ├── pipeline.py                 # End-to-end PipelineConfig and run_pipeline()
│   ├── data/loader.py              # UCI & OpenML dataset loaders
│   ├── preprocessing/
│   │   ├── eeg_filters.py          # Bandpass, high/low-pass, notch filters, artifact removal, CAR
│   │   └── pipeline.py             # sklearn pipelines, EEGFilterTransformer, EEGPreprocessor
│   ├── features/
│   │   ├── extractor.py            # Time, frequency, bandpower, wavelet, Hjorth signal features
│   │   └── engineer.py             # Vectorized tabular feature engineering
│   ├── models/
│   │   ├── classical.py            # sklearn model registry, voting/stacking ensembles, k-means
│   │   └── deep.py                 # PyTorch SimpleMLP, DeepMLP, ConvNet1D, AttentionMLP, ResidualMLP
│   ├── training/train.py           # Stratified splitting, CV, GridSearchCV, PyTorch training
│   ├── evaluation/metrics.py       # Classification, medical (sensitivity/specificity/PPV/NPV), bootstrap CI
│   ├── visualization/plots.py      # EDA, embedding, training-curve, and evaluation plots
│   └── utils/seed.py               # Reproducible RNG seeding
├── papers/                         # Publication PDF
├── epilepsy_ml_pipeline_demo.ipynb # Interactive end-to-end walkthrough built on `src/`
├── pyproject.toml
└── requirements.txt
```

## Publication & Citation

- **Title**: The Use of Machine Learning in Predicting Neurological Disorders for Epilepsy
- **Author**: Saniya Vaish, John P. Stevens High School, Edison, NJ, USA ([3017061@gmail.com](mailto:3017061@gmail.com))
- **Journal**: International Journal for Multidisciplinary Research (IJFMR), Volume 6(3), May–June 2024
- **ISSN**: 2582-2160
- **DOI**: [10.36948/ijfmr.2024.v06i03.22870](https://doi.org/10.36948/ijfmr.2024.v06i03.22870)
- **Full text**: [PDF](papers/The%20Use%20of%20Machine%20Learning%20in%20Predicting%20Neurological%20Disorders%20for%20Epilepsy.pdf)

### BibTeX

```bibtex
@article{vaish2024epilepsy,
  author  = {Vaish, Saniya},
  title   = {The Use of Machine Learning in Predicting Neurological Disorders for Epilepsy},
  journal = {International Journal for Multidisciplinary Research (IJFMR)},
  volume  = {6},
  number  = {3},
  pages   = {May-June},
  year    = {2024},
  issn    = {2582-2160},
  doi     = {10.36948/ijfmr.2024.v06i03.22870},
  url     = {https://www.ijfmr.com}
}
```
