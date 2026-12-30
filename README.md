# MERGE-Aff

**Multiscale Edge and Residue Graph Encoding for Binding Affinity Prediction**

MERGE-Aff predicts protein–protein binding free energy (ΔG) from a PDB structure and the chain IDs of its two binding partners. The model combines multiscale residue and edge features from the binding interface with ESM2 sequence embeddings and feeds the combined representation into a regression network.

## Model architecture

![MERGE-Aff architecture showing interface detection, multiscale topology and ESM2 encoding, feature fusion, and binding affinity prediction](figure/figure1.png)

[Original architecture figure (TIFF)](figure/figure1.tif)

## Installation

Use Python 3.9 to reproduce the verified CPU setup. The reference run used Python 3.9.21 and the package versions below.

```bash
git clone https://github.com/JZGaoBioinformaticsLab/MERGE-Aff.git
cd MERGE-Aff
python3.9 -m venv .venv
source .venv/bin/activate

python -m pip install \
  torch==2.7.0 transformers==4.49.0 numpy==1.26.4 pandas==2.2.3 \
  biopython==1.78 tqdm==4.67.1 safetensors==0.5.3 huggingface-hub==0.29.2
```

PyTorch and Transformers run the models, Biopython reads PDB structures, NumPy and pandas handle arrays and CSV files, and tqdm displays progress. The setup below uses `huggingface-hub` to download ESM2 and `safetensors` to load its weights. For a CUDA installation, choose the PyTorch build for your platform. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

Benchmark evaluation also uses `scipy` and `scikit-learn`. Training additionally uses `matplotlib` and `seaborn` to generate plots. The example predictions only require the packages in the installation command above.

## Download and configure ESM2

The repository includes the MERGE-Aff checkpoint at `model/best_model.pt`. Download the ESM2 650M backbone and its tokenizer files separately. The following command fetches the Hugging Face revision used for the reference run and saves it outside the repository. [ESM2 model files](https://huggingface.co/biohub/esm2_t33_650M_UR50D/tree/main) · [Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/guides/download)

```bash
export MERGEAff_ESM2_PATH="$HOME/.cache/esm2_models/facebook_esm2_t33_650M_UR50D"

python - <<'PY'
import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="biohub/esm2_t33_650M_UR50D",
    revision="08e4846e537177426273712802403f7ba8261b6c",
    local_dir=os.environ["MERGEAff_ESM2_PATH"],
    allow_patterns=[
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    ],
)
PY
```

If ESM2 is already downloaded, set `MERGEAff_ESM2_PATH` to the local directory containing the model and tokenizer files. The script loads ESM2 from disk.

## Run the example predictions

From the repository root, run the pretrained model on the three structures listed in [`PDB/predict.csv`](PDB/predict.csv).

```bash
python code/predict.py \
  --pdb-dir PDB \
  --csv PDB/predict.csv \
  --model-path model/best_model.pt \
  --output PDB/predictions.local.csv \
  --cpu
```

The command uses a separate output path so you can compare it with the checked-in [`PDB/predictions.csv`](PDB/predictions.csv). Omit `--cpu` to let the script use CUDA when available. Use `--cache-dir PATH` to save and reuse computed features across runs.

| PDB ID | Ligand chains | Receptor chains | Reference `predicted_dG` |
| --- | --- | --- | ---: |
| `1WEJ` | `H, L` | `F` | -12.0066 |
| `1PPE` | `E` | `I` | -13.5507 |
| `1PVH` | `A` | `B` | -9.8052 |

All three reference rows have `status=success`. Compare the generated CSV with the reference using the command below. Small numerical differences can occur across hardware or package versions.

```bash
diff -u PDB/predictions.csv PDB/predictions.local.csv
```

### Predict your own complexes

Use one CSV row per complex with the columns `pdb`, `ligand`, and `receptor`. Use the chain IDs from the PDB file and quote a multi-chain field such as `"H,L"`. The two chain groups must be disjoint. The script looks for `<pdb>.pdb` under `--pdb-dir`. An optional `pdb_path` column can specify a path relative to that directory or an absolute path.

The output preserves input row order and reports `predicted_dG` and `status` for each complex. A failed row has a blank prediction and an error message in `status`.
