# Gastro MoE

A compact source release containing the GastroMoE model, training code, and data. Training starts from scratch; no pretrained weights are required.

## Quick start

Use Python 3.12 and install a PyTorch build suitable for your CPU or CUDA environment. The tested environment used PyTorch 2.2.0+cu118; dependency versions are listed in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --device cuda:0
```

Use `--device cpu` to run on CPU, or omit `--device` to choose automatically. Defaults: seed **42**, **150** source pretraining epochs, **100** fine-tuning epochs per target dataset, and **6** experts.

For a short workflow check:

```bash
python main.py --pretrain-epochs 1 --finetune-epochs 1
```

New checkpoints and predictions are written to `outputs/run_<time>/`, which is excluded from Git. Set `--output NEW_DIRECTORY` to choose another destination. Test prediction CSVs contain three columns: `name,label,prediction`. Each record is one experiment–gene pair; labels and predictions are in the original expression scale.



# README
