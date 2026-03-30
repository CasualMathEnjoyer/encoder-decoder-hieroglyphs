# Encoder–decoder hieroglyph transliteration

Transformer-based sequence-to-sequence model for hieroglyph transliteration: source is space-separated tokenized hieroglyphic text, target is transliteration (e.g. Manuel de Codage). Data uses `_` as word-boundary marker in targets.

This repository is a standalone copy of the code from `Hier/2_en_de_transformer`, with paths and dependencies adjusted so everything runs from a single folder.

## Environment

Create and activate the conda environment:

```bash
cd /path/to/encoder_decoder_hiero_transliteration
conda env create -f environment.yml
conda activate encoder_decoder_hiero
```

To update an existing env:

```bash
conda env update -f environment.yml --prune
```

Requirements: Python 3.11, TensorFlow 2.19+, Keras 3, keras-nlp, numpy, tqdm, matplotlib, pandas, evaluate + datasets (for ROUGE/BLEU), sacrebleu, rouge_score.

## Layout

| Path | Purpose |
|------|--------|
| **data/** | Train/val/test text files (source and target). Included data is a subset; replace with full corpus for full training. |
| **models/** | Saved models and run artifacts (created at runtime; gitignored). |
| **processed_data_plk/** | Cached tokenized data pickle (created at runtime; gitignored). |
| **outputs/** | Prediction text from testing (gitignored). |
| **run_settings.json** | Paths, data files, train/test flags, batch size, etc. |
| **model_settings.json** | Transformer layout: h, d_k, d_v, d_ff, d_model, n. |
| **model_compile_settings.json** | Optimizer, loss, metrics. |

Paths in `run_settings.json` are relative to the project root. The pipeline resolves them to absolute paths when running.

## Data

- **data/src-sep-train.txt**, **data/tgt-train.txt** – training (source lines and target lines, 1:1).
- **data/src-sep-val.txt**, **data/tgt-val.txt** – validation.
- **data/src-sep-test.txt**, **data/tgt-test.txt** – test.

Source files are space-separated tokens; target files use the same tokenization with `_` for word boundaries. You can replace the included subset with the full Ramses/SAILOR-style corpus if needed.

## Run the pipeline

From the project root with `encoder_decoder_hiero` activated:

```bash
python s2s_arguments.py --model_settings model_settings.json --model_compile_settings model_compile_settings.json --run_settings run_settings.json
```

Or call the pipeline module with defaults:

```bash
python s2s_transformer_pipeline.py
```

This uses `model_settings.json`, `model_compile_settings.json`, and `run_settings.json` in the project root. In `run_settings.json` you can set:

- **all_models_path** – directory for saved models (default: `models`).
- **model_name_short** – subfolder and model name.
- **new_model** – 1 to train from scratch, 0 to resume.
- **new_class_dict** – 1 to rebuild vocab and cached data from data files, 0 to reuse `class_data` pickle.
- **train** / **test** – whether to train and/or run test-set evaluation.
- **class_data** – path to cached Data pickle (e.g. `processed_data_plk/data.plk`).

Training saves the model and history under `{all_models_path}/{model_name_short}/`. Test results and metrics are written there and printed to the console; predictions are also saved under **outputs/** by `testing_s2s`.

**Fine-tuning / custom test** fields (`finetune_source`, `finetune_tgt`, `custom_test_src`, `custom_test_tgt`) are empty by default. They are only used when `finetune_model` or `use_custom_testing` are set to `true`. Supply your own data paths if you enable them.

## Scripts and modules

- **s2s_arguments.py** – CLI entry: loads the three JSON configs and calls the pipeline.
- **s2s_transformer_pipeline.py** – Full pipeline: data load/prepare, train, test, save model and metrics; uses `visualization.plot_model_history` for training curves.
- **Utils/** – data_preparation, model_function (load/save/translate), Tokens, TransformerUtils.
- **model_file_mine.py** – Keras 3 encoder–decoder (custom layers, MultiHeadAttention).
- **model_file_2.py** – Legacy encoder–decoder used for loading older checkpoints.
- **testing_s2s.py** – Metrics and prediction output (RLEV, word/char accuracy, ROUGE, BLEU, gold); used by the pipeline during test.
- **metrics_evaluation/** – Word-level and Levenshtein-style metrics.
- **visualization/plot_model_history.py** – Plot training accuracy/loss from saved history.

## Paths summary

All config paths are relative to the repo root. The pipeline turns them into absolute paths using the script location, so you can run from any working directory as long as you run the scripts from the repo root (or pass absolute config paths).
