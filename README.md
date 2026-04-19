# aih-high-risk-project

Scripts for **fine-tuning and evaluating vision–language models** on the [MIMIC-CXR-VQA](https://physionet.org/content/medical-cxr-vqa-dataset/) dataset used in this project.

## Scripts

| Script | Purpose |
|--------|---------|
| `mvqa-train.py` | LoRA fine-tuning of OctoMed-7B or base Qwen2.5-VL-7B-Instruct on rows from the VQA CSV, saving model checkpoints. |
| `mvqa-test.py` | Run inference on validation examples, score predictions (F1 score and exact match), and write results to a CSV. |

Both scripts expect the MIMIC-CXR-VQA and MIMIC-CRX-JPG datasets to be installed locally at `physionet.org/files/`. `mvqa-test.py` expects local snapshots of models under `models/`.

## Usage

Run either script with `--help` for full options (splits, question types, batch size, output paths, long vs short prompts, etc.).

```bash
python3 mvqa-train.py --help
python3 mvqa-test.py --help
```
