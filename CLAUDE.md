# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Architecture

Two independent prediction modules plus a merge script:

### `mofsynth/` — Synthesizability prediction from CIF files

PU-learning CGCNN (Crystal Graph Convolutional Neural Network) that predicts a CLscore for each MOF.

- **Pipeline**: `.cif` files → `generate_crystal_graph.py` (pre-compute neighbor graphs as pickle files) → `predict_PU_learning.py` (ensemble inference across 100 bagged checkpoint models) → `test_results_ensemble_Nmodels.csv`
- **Input requirements per CIF set**: `id_prop.csv` (columns: crystal_id,label) and `atom_init.json` (element embedding) must exist alongside CIF files
- **CGCNN implementation**: `mofsynth/cgcnn/` — `model_PU_learning.py` (ConvLayer + CrystalGraphConvNet), `data_PU_learning.py` (CIFData dataset, collation, bagging split, bootstrap aggregation)
- **Key detail**: uses softmax to NLLLoss, `CrystalGraphConvNet` outputs log-softmax of 2 classes (synthesizable / not)
- **Pretrained models**: 100 checkpoints in `trained_models/` (each ~1.7MB)

### `mofsimplify_extensions/` — Thermal stability prediction

Batch thermal-stability prediction requiring an external MOFSimplify installation. Not standalone.

- **BatchThermalPredictor class** in `batch_thermal_prediction.py`: loads a TF Keras ANN model, computes RAC descriptors via `molSimplify` + geometric descriptors via Zeo++, scales features, predicts temperature
- **Dependencies**: separate MOFSimplify root with thermal ANN model + Zeo++ binary; conda env with `molSimplify`, `tensorflow`, `pymatgen`
- **Feature pipeline**: Ligand/SBU/metal-center descriptors → CSV files → feature mapping → merge with geometric features → StandardScaler transform → ANN inference
- **`optimize_structures.py`**: preprocessor to push apart overlapping atoms in generated CIFs (used before thermal prediction)

### `scripts/` — Combined workflow

- `merge_predictions.py`: merges synth and thermal CSV outputs on `mof_id` column (outer join)
- `run_combined_pipeline.sh`: full end-to-end pipeline (graph gen → synth prediction → thermal prediction → merge)

## Environment Setup

```bash
# Synthesizability (PyTorch + pymatgen)
conda env create -f envs/mofsynth_environment.yml
conda activate mofsynth

# Thermal stability (TensorFlow + molSimplify)
conda env create -f envs/thermal_environment.yml
conda activate mof-thermal
```

## Commands

### Synthesizability prediction
```bash
python mofsynth/generate_crystal_graph.py --cifs ./cifs --n 12 --r 8 --f ./crystal_graph
python mofsynth/predict_PU_learning.py --bag 100 --graph ./crystal_graph --cifs ./cifs --modeldir ./mofsynth/trained_models
```

### Thermal stability prediction
```bash
python mofsimplify_extensions/optimize_structures.py --input-folder ./raw_cifs --output-folder ./optimized_cifs
python mofsimplify_extensions/batch_thermal_prediction.py --mofsimplify-root ./mofsimplify_root --cif-folder ./optimized_cifs --output-dir ./thermal_results
```

### Merge results
```bash
python scripts/merge_predictions.py --synth-csv test_results_ensemble_100models.csv --thermal-csv ./thermal_results/thermal_predictions.csv --output ./combined_predictions.csv
```

### Combined pipeline
```bash
bash scripts/run_combined_pipeline.sh /path/to/mofsimplify_root ./cifs ./crystal_graph ./output
```

## Key Design Details

- No package installer or setup.py — scripts are run directly as `python path/to/script.py`
- `predict_PU_learning.py` does both individual model inference and bootstrap aggregation; results written to `test_results_ensemble_{bag}models.csv`
- CGCNN starts with `atom_init.json` embeddings and computes GaussianDistance-based neighbor features
- Thermal predictor matches input RAC feature names to canonical names via `create_feature_mapping()`, falls back to training-set mean for missing features
- GPU is auto-detected; pass `--disable-cuda` to force CPU for synth prediction
