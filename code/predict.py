import os
import sys
import argparse
import traceback
import pandas as pd
import numpy as np
import torch
import warnings
from pathlib import Path
from implementation import require_current_checkpoint
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_trained_model(model_path, device, cache_dir):
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except Exception as e:
        raise

    require_current_checkpoint(checkpoint)

    from interface_detector import InterfaceDetector
    from simplicial_complex import SimplexBuilder
    from feature_extractor import ProteinFeatureExtractor
    from model import ProteinAffinityPredictor, ProteinInteractionModel
    from cache import Cache

    interface_cutoff = 8.0
    simplex_thresholds = [2.0, 2.5, 3.0, 3.5, 4.0]

    interface_detector = InterfaceDetector(interface_cutoff=interface_cutoff, device=device)
    simplex_builder = SimplexBuilder(distance_thresholds=simplex_thresholds, device=device)

    feature_extractor = ProteinFeatureExtractor(
        input_dim_0=20,
        input_dim_1=16,
        n_layers=3,
        distance_thresholds=simplex_thresholds
    ).to(device)

    esm2_model = None
    try:
        from esm2_feature import ESM2ProteinRepresentationModule

        original_stdout = sys.stdout
        try:
            sys.stdout = open(os.devnull, 'w')
            esm2_model = ESM2ProteinRepresentationModule(
                esm_model_name="facebook/esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device
            ).to(device)
        finally:
            sys.stdout.close()
            sys.stdout = original_stdout
    except Exception as e:
        raise RuntimeError(f'Cannot initialize ESM2: {e}') from e

    original_stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, 'w')
        predictor = ProteinAffinityPredictor(
            feature_extractor=feature_extractor,
            esm2_model=esm2_model,
            hidden_dims=[512, 256],
            dropout_rate=checkpoint.get('model_config', {}).get('dropout', 0.1)
        ).to(device)
    finally:
        sys.stdout.close()
        sys.stdout = original_stdout

    feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
    predictor.load_state_dict(checkpoint['predictor_state_dict'])

    # Cache is optional. When enabled, missing features are computed and stored.
    cache = Cache(cache_dir=cache_dir, readonly=False) if cache_dir else None

    model = ProteinInteractionModel(
        interface_detector=interface_detector,
        simplex_builder=simplex_builder,
        feature_extractor=feature_extractor,
        predictor=predictor,
        esm2_feature_extractor=esm2_model,
        interface_cache=cache
    )

    model.feature_extractor.eval()
    model.predictor.eval()

    model_info = {
        'epoch': checkpoint.get('epoch', 'Unknown'),
        'best_val_correlation': checkpoint.get('metrics', {}).get('val_corr', 'Unknown'),
    }

    return model, model_info


def parse_chains(chain_str):
    """Parse chain IDs separated by commas or underscores."""
    if pd.isna(chain_str):
        return []
    return [chain.strip() for group in str(chain_str).split('_')
            for chain in group.split(',') if chain.strip()]


def resolve_pdb_file(pdb_dir, pdb_id, pdb_path=''):
    """Resolve an explicit path or match the PDB ID to a file in pdb_dir."""
    base = Path(pdb_dir)
    if not pd.isna(pdb_path) and str(pdb_path).strip():
        path = Path(str(pdb_path).strip()).expanduser()
        if not path.is_absolute():
            path = base / path
        if not path.is_file() or path.suffix.lower() != '.pdb':
            raise FileNotFoundError(f'PDB file not found: {path}')
        return path

    pdb_id = str(pdb_id).strip()
    if not pdb_id or Path(pdb_id).name != pdb_id or pdb_id in ('.', '..'):
        raise ValueError('pdb must be a nonempty file name or PDB ID')
    filename = pdb_id if pdb_id.lower().endswith('.pdb') else f'{pdb_id}.pdb'
    exact = base / filename
    if exact.is_file():
        return exact
    matches = [path for path in base.iterdir()
               if path.is_file() and path.name.casefold() == filename.casefold()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous PDB file name: {filename}; specify pdb_path')
    raise FileNotFoundError(f'PDB file not found: {exact}')


def predict(model, df, pdb_dir, device, cache):
    """Predict dG for each input row. The feature cache is optional."""
    model.feature_extractor.eval()
    model.predictor.eval()
    results = []

    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc='Predicting'):
            result = {
                'pdb': row['pdb'],
                'ligand': row['ligand'],
                'receptor': row['receptor'],
                'predicted_dG': np.nan,
                'status': 'failed',
            }
            try:
                pdb_file = resolve_pdb_file(pdb_dir, row['pdb'], row.get('pdb_path', ''))
                ligand_chains = parse_chains(row['ligand'])
                receptor_chains = parse_chains(row['receptor'])
                if not ligand_chains or not receptor_chains:
                    raise ValueError('Both ligand and receptor chain groups are required')
                if (len(set(ligand_chains)) != len(ligand_chains)
                        or len(set(receptor_chains)) != len(receptor_chains)):
                    raise ValueError('Duplicate chain ID in a binding partner')
                if set(ligand_chains) & set(receptor_chains):
                    raise ValueError('Ligand and receptor chain groups must be disjoint')
                # Interface detection can skip missing chains, yielding a partial complex.
                chain_data = model.interface_detector._extract_residue_data(str(pdb_file))
                missing = sorted((set(ligand_chains) | set(receptor_chains)) - set(chain_data))
                if missing:
                    raise ValueError(f'Missing chains or chains without usable residues: {missing}')

                prediction = model.predict_affinity(str(pdb_file), ligand_chains, receptor_chains)
                if not prediction.get('success'):
                    raise RuntimeError(prediction.get('error', 'Model prediction failed'))
                value = float(prediction['predicted_dG'])
                if not np.isfinite(value):
                    raise FloatingPointError('Non-finite prediction')
                result['predicted_dG'] = round(value, 4)
                result['status'] = 'success'
            except Exception as exc:
                result['status'] = f'error: {exc}'
            results.append(result)

    return pd.DataFrame(results, columns=['pdb', 'ligand', 'receptor', 'predicted_dG', 'status'])


def main():
    parser = argparse.ArgumentParser(description='Protein Binding Affinity Prediction')

    parser.add_argument('--csv', default=None,
                        help='Input CSV (default: predict.csv in pdb_dir). Required columns: pdb, ligand, receptor; pdb_path is optional.')
    parser.add_argument('--model_path', '--model-path', default=os.path.join(PROJECT_ROOT, 'model', 'best_model.pt'),
                        help='Path to trained checkpoint')
    parser.add_argument('--pdb_dir', '--pdb-dir', default=os.path.join(PROJECT_ROOT, 'PDB'),
                        help='Base directory containing PDB files')
    parser.add_argument('--cache_dir', '--cache-dir', default=None,
                        help='Optional NPZ cache directory; missing features are computed automatically')
    parser.add_argument('--output', default=None,
                        help='Output CSV path (default: predictions.csv in pdb_dir)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU usage')

    args = parser.parse_args()

    if args.csv is None:
        args.csv = os.path.join(args.pdb_dir, 'predict.csv')
    if args.output is None:
        args.output = os.path.join(args.pdb_dir, 'predictions.csv')
    if Path(args.csv).resolve() == Path(args.output).resolve():
        parser.error('Output must not overwrite the input CSV')

    print("=" * 70)
    print("PROTEIN BINDING AFFINITY PREDICTION")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Device: {device}")

    try:
        df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
        print(f"Loaded {len(df)} entries from CSV")

        required_cols = ['pdb', 'ligand', 'receptor']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            print(f"Missing required columns: {missing}")
            return 1

        if df.empty:
            raise ValueError('Input CSV contains no complexes')
        if not Path(args.pdb_dir).is_dir():
            raise FileNotFoundError(f'PDB directory not found: {args.pdb_dir}')

        model, model_info = load_trained_model(args.model_path, device, args.cache_dir)

        cache = model.interface_cache

        results_df = predict(model, df, args.pdb_dir, device, cache)

        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(args.output, index=False)

        total = len(results_df)
        success = (results_df['status'] == 'success').sum()
        failed = total - success

        print(f"\n{'=' * 70}")
        print("PREDICTION SUMMARY")
        print(f"{'=' * 70}")
        print(f"  Total: {total}, Success: {success}, Failed: {failed}, Rate: {success / total * 100:.1f}%")

        if success > 0:
            preds = results_df.loc[results_df['status'] == 'success', 'predicted_dG']
            print(f"  dG range: [{preds.min():.2f}, {preds.max():.2f}], mean: {preds.mean():.2f}")

        if failed > 0:
            failed_df = results_df[results_df['status'] != 'success']
            for _, row in failed_df.iterrows():
                print(f"  FAILED {row['pdb']}: {row['status']}")

        print(f"\nResults saved to: {args.output}")
        print(f"{'=' * 70}")

        return 0 if failed == 0 else 1

    except Exception as e:
        print(f"Prediction failed: {str(e)}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

# From the project root: python code/predict.py
