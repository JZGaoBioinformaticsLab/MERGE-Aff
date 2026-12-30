import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import json
import argparse
import traceback
from tqdm import tqdm
from scipy import stats
import warnings
import io
import contextlib
from implementation import IMPLEMENTATION_VERSION
from batching import make_batch_indices

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_optimizer(model, learning_rate, weight_decay):
    added_param_ids = set()
    param_groups = []
    
    params_with_decay = []
    normalization_ids = {
        id(param)
        for module in model.predictor.modules()
        if isinstance(module, (nn.BatchNorm1d, nn.LayerNorm))
        for param in module.parameters(recurse=False)
    }
    for name, param in model.predictor.named_parameters():
        if param.requires_grad and id(param) not in normalization_ids and 'norm' not in name.lower():
            param_id = id(param)
            if param_id not in added_param_ids:
                params_with_decay.append(param)
                added_param_ids.add(param_id)
    
    if params_with_decay:
        param_groups.append({
            'params': params_with_decay,
            'weight_decay': weight_decay
        })
    
    params_no_decay = []
    for name, param in model.predictor.named_parameters():
        if param.requires_grad and (id(param) in normalization_ids or 'norm' in name.lower()):
            param_id = id(param)
            if param_id not in added_param_ids:
                params_no_decay.append(param)
                added_param_ids.add(param_id)
    
    if params_no_decay:
        param_groups.append({
            'params': params_no_decay,
            'weight_decay': 0.0
        })
    
    total_params = sum(p.numel() for p in model.predictor.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    print(f"Parameter groups: {len(param_groups)}")
    
    optimizer = optim.Adam(param_groups, lr=learning_rate)
    return optimizer


def parse_chains(chain_str):
    if pd.isna(chain_str) or chain_str == '':
        return []
    chains = []
    for group in chain_str.split('_'):
        chains.extend([c.strip() for c in group.split(',') if c.strip()])
    return chains


def prepare_batch(df, batch_indices, pdb_dir):
    batch = []
    for idx in batch_indices:
        row = df.iloc[idx]
        pdb_file = (row['pdb_path'] if os.path.isabs(row['pdb_path']) else os.path.join(pdb_dir, row['pdb_path'].lstrip('./')))
        ligand_chains = parse_chains(row['ligand'])
        receptor_chains = parse_chains(row['receptor'])
        
        if not os.path.isfile(pdb_file) or not ligand_chains or not receptor_chains:
            raise ValueError(f'Invalid training sample {row["pdb"]}: {pdb_file}')
        if not np.isfinite(float(row['dG'])):
            raise ValueError(f'Non-finite target for {row["pdb"]}')
        if os.path.exists(pdb_file) and ligand_chains and receptor_chains:
            batch.append({
                'pdb_file': pdb_file,
                'ligand_chains': ligand_chains,
                'receptor_chains': receptor_chains,
                'dG': float(row['dG']),
                'pdb_id': row['pdb']
            })
    return batch


def process_batch(model, batch, device, cache, is_training=True):
    """Encode variable-size graphs separately, then call the MLP once per batch."""
    if not batch:
        raise ValueError('Empty batch')
    embeddings = []
    targets = []
    for sample in batch:
        try:
            topo_data = cache.get_topology(
                sample['pdb_file'], sample['ligand_chains'], sample['receptor_chains'],
                thresholds=[2.0, 2.5, 3.0, 3.5, 4.0]
            )
            esm2_features = cache.get_esm2_features(
                sample['pdb_file'], sample['ligand_chains'], sample['receptor_chains'],
                patch_size=128
            )
            if not topo_data or esm2_features is None:
                raise ValueError('Missing v2 cache entry; rebuild the feature cache first')
            if 'scales' in topo_data and any(
                topo_data[f'scale_{threshold}']['num_0'] <= 0
                for threshold in topo_data['scales']
            ):
                raise ValueError('Topology contains no residues')
            topo_torch = model._convert_complex_to_torch(topo_data, device)
            esm2_torch = torch.as_tensor(esm2_features, dtype=torch.float32, device=device)
            topo_embedding = model.feature_extractor(topo_torch).reshape(-1)
            esm2_embedding = model.esm2_feature_extractor(esm2_torch).reshape(-1)
            embeddings.append(torch.cat([topo_embedding, esm2_embedding], dim=-1))
            targets.append(sample['dG'])
        except Exception as exc:
            raise RuntimeError(f"Sample {sample['pdb_id']} failed: {exc}") from exc
    combined = torch.stack(embeddings, dim=0)
    if is_training and combined.shape[0] < 2:
        raise ValueError('A training batch needs at least two valid samples for BatchNorm')
    predictions = model.predictor.predictor(combined).reshape(-1)
    targets = torch.tensor(targets, dtype=torch.float32, device=device)
    if not torch.isfinite(predictions).all():
        raise FloatingPointError('Non-finite predictions')
    return predictions, targets


def audit_training_inputs(train_df, val_df, pdb_dir, cache):
    report = {'implementation_version': IMPLEMENTATION_VERSION, 'splits': {}}
    for name, df in [('train', train_df), ('validation', val_df)]:
        samples = prepare_batch(df, range(len(df)), pdb_dir)
        missing = [sample['pdb_id'] for sample in samples if not cache.has_features(
            sample['pdb_file'], sample['ligand_chains'], sample['receptor_chains']
        )]
        if missing:
            raise ValueError(f'{name}: {len(missing)} samples lack v2 features; examples: {missing[:10]}')
        valid_lengths = []
        for sample in samples:
            features = np.asarray(cache.get_esm2_features(
                sample['pdb_file'], sample['ligand_chains'], sample['receptor_chains'], 128
            ))
            if features.shape != (128, 1280) or not np.isfinite(features).all():
                raise ValueError(f"Invalid ESM2 features for {sample['pdb_id']}: {features.shape}")
            valid_lengths.append(int(np.any(features != 0, axis=-1).sum()))
        if not valid_lengths or min(valid_lengths) == 0:
            raise ValueError(f'{name}: empty dataset or all-padding sample')
        report['splits'][name] = {
            'samples': len(samples), 'cached_samples': len(samples),
            'samples_with_padding': sum(n < 128 for n in valid_lengths),
            'valid_residues_min': min(valid_lengths), 'valid_residues_max': max(valid_lengths),
        }
    return report


def train_epoch(model, train_df, pdb_dir, batch_size, optimizer, criterion, device, epoch, cache):
    model.predictor.train()
    indices = np.random.permutation(len(train_df))
    batches = make_batch_indices(indices, batch_size, training=True)
    all_predictions, all_targets = [], []
    total_loss = 0.0
    for idx in tqdm(batches, desc=f'Train Epoch {epoch+1}'):
        batch = prepare_batch(train_df, idx, pdb_dir)
        optimizer.zero_grad(set_to_none=True)
        predictions, targets = process_batch(model, batch, device, cache, is_training=True)
        loss = criterion(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(batch)
        all_predictions.extend(predictions.detach().cpu().tolist())
        all_targets.extend(targets.detach().cpu().tolist())
    return {
        'loss': total_loss / len(all_targets),
        'correlation': safe_correlation(all_predictions, all_targets),
        'successful_batches': len(batches), 'total_batches': len(batches),
        'n_samples': len(all_targets),
    }


def safe_correlation(predictions, targets):
    if len(predictions) < 2 or np.std(predictions) == 0 or np.std(targets) == 0:
        return 0.0
    return float(stats.pearsonr(predictions, targets)[0])


def validate(model, val_df, pdb_dir, batch_size, criterion, device, cache, dataset_name='Validation'):
    model.predictor.eval()
    batches = make_batch_indices(np.arange(len(val_df)), batch_size)
    all_predictions, all_targets = [], []
    total_loss = 0.0
    with torch.no_grad():
        for idx in tqdm(batches, desc=dataset_name):
            batch = prepare_batch(val_df, idx, pdb_dir)
            predictions, targets = process_batch(model, batch, device, cache, is_training=False)
            loss = criterion(predictions, targets)
            total_loss += loss.item() * len(batch)
            all_predictions.extend(predictions.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())
    if not all_targets:
        raise ValueError('Validation has no samples')
    from sklearn.metrics import r2_score
    return {
        'loss': total_loss / len(all_targets),
        'correlation': safe_correlation(all_predictions, all_targets),
        'mae': float(np.mean(np.abs(np.array(all_predictions) - all_targets))),
        'r2': float(r2_score(all_targets, all_predictions)) if len(all_targets) > 1 else 0.0,
        'successful_batches': len(batches), 'total_batches': len(batches),
        'n_samples': len(all_targets),
    }



def convert_numpy_to_python(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_to_python(item) for item in obj)
    elif isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    elif isinstance(obj, np.ndarray) and obj.ndim == 0:
        return obj.item()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def save_model_pytorch26_compatible(model, filepath, epoch, metrics, config, optimizer=None, history=None):
    save_data = {
        'implementation_version': IMPLEMENTATION_VERSION,
        'epoch': int(epoch),
        'feature_extractor_state_dict': model.feature_extractor.state_dict(),
        'predictor_state_dict': model.predictor.state_dict(),
        'metrics': convert_numpy_to_python(metrics),
        'model_config': convert_numpy_to_python(config),
        'pytorch_version': torch.__version__,
        'save_format': 'pytorch_2.6_compatible',
        'numpy_converted': True
    }
    
    if optimizer is not None:
        save_data['optimizer_state_dict'] = optimizer.state_dict()
    
    if history is not None:
        save_data.update(convert_numpy_to_python(history))
    
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            torch.save(save_data, filepath)
    except Exception as e:
        raise


def initialize_model(device, cache_dir, dropout_rate=0.1):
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
        distance_thresholds=tuple(simplex_thresholds)
    ).to(device)
    
    esm2_model = None
    try:
        from esm2_feature import ESM2ProteinRepresentationModule
        
        with contextlib.redirect_stdout(io.StringIO()):
            esm2_model = ESM2ProteinRepresentationModule(
                esm_model_name="facebook/esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device
            ).to(device)
        
    except Exception as e:
        raise RuntimeError(f'Cannot initialize ESM2: {e}') from e
    
    with contextlib.redirect_stdout(io.StringIO()):
        predictor = ProteinAffinityPredictor(
            feature_extractor=feature_extractor,
            hidden_dims=[512, 256],
            esm2_model=esm2_model,
            dropout_rate=dropout_rate
        ).to(device)
    
    cache = Cache(cache_dir=cache_dir, readonly=True)
    
    model = ProteinInteractionModel(
        interface_detector=interface_detector,
        simplex_builder=simplex_builder,
        feature_extractor=feature_extractor,
        predictor=predictor,
        esm2_feature_extractor=esm2_model,
        interface_cache=cache
    )
    
    return model


def load_split_data(data_splits_dir):
    train_file = os.path.join(data_splits_dir, 'train.csv')
    val_file = os.path.join(data_splits_dir, 'val.csv')
    
    for file_path, name in [(train_file, 'train'), (val_file, 'validation')]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"{name.capitalize()} file not found: {file_path}")
    
    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)
    
    print(f"Loaded: Train={len(train_df)}, Val={len(val_df)}")
    
    return train_df, val_df


def create_training_plots(train_history, output_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-white')
    sns.set_palette("husl")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    ax1 = axes[0]  
    epochs = range(1, len(train_history['train_losses']) + 1)
    ax1.plot(epochs, train_history['train_losses'], 'b-', label='Training', linewidth=2)
    ax1.plot(epochs, train_history['val_losses'], 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Training and Validation MSE Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(epochs, train_history['train_corrs'], 'b-', label='Training', linewidth=2)
    ax2.plot(epochs, train_history['val_corrs'], 'r-', label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Correlation')
    ax2.set_title('Training and Validation Correlation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'training_curves.pdf'), bbox_inches='tight')
    plt.close()


def train_model(args):
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for full training; choose --device cuda:0 on the training server')
    torch.cuda.set_device(device)
    if args.batch_size < 2 or args.epochs < 1:
        raise ValueError('batch-size must be >= 2 and epochs must be >= 1')
    if len(os.listdir(args.output_dir)):
        raise FileExistsError('Output directory is not empty; choose a new run directory to preserve existing results')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    train_df, val_df = load_split_data(args.data_splits_dir)
    
    model = initialize_model(device, args.cache_dir, args.dropout_rate)
    cache = model.interface_cache
    input_audit = audit_training_inputs(train_df, val_df, args.pdb_dir, cache)
    with open(os.path.join(args.output_dir, 'input_audit.json'), 'w') as f:
        json.dump(input_audit, f, indent=2)
    
    optimizer = setup_optimizer(
        model, 
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.7, patience=5, min_lr=1e-6
    )
    criterion = nn.MSELoss()
    
    print(f"Training config: batch_size={args.batch_size}, lr={args.learning_rate}, wd={args.weight_decay}")
    print(f"Loss function: MSE | Early stopping criterion: Validation MSE Loss")
    
    best_val_loss = float('inf')
    best_epoch = 0
    patience = 15
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    train_corrs = []
    val_corrs = []
    
    start_time = time.time()
    
    print(f"\nStarting training for {args.epochs} epochs (early stop patience={patience})...")
    print("=" * 80)
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 60)
        
        train_metrics = train_epoch(
            model, train_df, args.pdb_dir, args.batch_size, 
            optimizer, criterion, device, epoch, cache
        )
        
        val_metrics = validate(
            model, val_df, args.pdb_dir, args.batch_size, 
            criterion, device, cache, "Validation"
        )
        
        bn_counts = {name: int(layer.num_batches_tracked.item())
                     for name, layer in model.predictor.predictor.named_modules()
                     if isinstance(layer, nn.BatchNorm1d)}
        if not bn_counts or not all(value > 0 for value in bn_counts.values()):
            raise RuntimeError('BatchNorm running statistics were not updated')
        input_audit['batchnorm_num_batches_tracked'] = bn_counts
        input_audit['last_epoch_train_samples'] = train_metrics['n_samples']
        input_audit['last_epoch_validation_samples'] = val_metrics['n_samples']
        with open(os.path.join(args.output_dir, 'input_audit.json'), 'w') as f:
            json.dump(input_audit, f, indent=2)

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_metrics['loss'])
        new_lr = optimizer.param_groups[0]['lr']
        
        train_losses.append(train_metrics['loss'])
        val_losses.append(val_metrics['loss'])
        train_corrs.append(train_metrics['correlation'])
        val_corrs.append(val_metrics['correlation'])
        
        print(f"\nResults:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Corr: {train_metrics['correlation']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Corr: {val_metrics['correlation']:.4f}, MAE: {val_metrics['mae']:.4f}")
        print(f"  LR: {current_lr:.2e}")
        
        if new_lr != current_lr:
            print(f"  LR reduced to: {new_lr:.2e}")
        
        improved = False
        
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_epoch = epoch
            patience_counter = 0
            improved = True
            
            print(f"  NEW BEST val MSE loss: {best_val_loss:.4f}")
            
            model_path = os.path.join(args.output_dir, 'best_model.pt')
            save_model_pytorch26_compatible(
                model, model_path, epoch,
                {'val_loss': best_val_loss, 'val_corr': val_metrics['correlation']},
                {'dropout': args.dropout_rate, 'lr': args.learning_rate, 'wd': args.weight_decay,
                 'batch_size': args.batch_size, 'seed': args.seed, 'device': str(device)},
                optimizer=optimizer
            )
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses, 
        'train_corrs': train_corrs,
        'val_corrs': val_corrs,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        'training_time': training_time,
        'final_epoch': epoch + 1
    }
    
    results = {
        'implementation_version': IMPLEMENTATION_VERSION,
        'dataset_info': {
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'total_samples': len(train_df) + len(val_df)
        },
        'training_results': {
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'training_time_minutes': training_time / 60,
            'total_epochs': epoch + 1
        },
        'model_config': {
            'architecture': '1232D->512->256->1',
            'topology_dim': '720D',
            'esm2_dim': '512D',
            'activation': 'ReLU',
            'normalization': 'BatchNorm1d',
            'dropout': args.dropout_rate,
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'batch_size': args.batch_size,
            'interface_cutoff': 8.0,
            'distance_thresholds': [2.0, 2.5, 3.0, 3.5, 4.0],
            'mlp_layers': 2,
            'loss_function': 'MSE',
            'early_stopping_criterion': 'Validation MSE Loss'
        }
    }
    
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(convert_numpy_to_python(history), f, indent=2)
    
    with open(os.path.join(args.output_dir, 'training_results.json'), 'w') as f:
        json.dump(convert_numpy_to_python(results), f, indent=2)
    
    create_training_plots(history, args.output_dir)
    
    print(f"\n{'=' * 80}")
    print("TRAINING COMPLETED")
    print(f"{'=' * 80}")
    print(f"Time: {training_time/60:.2f} minutes")
    print(f"Best Epoch: {best_epoch + 1}, Val MSE Loss: {best_val_loss:.4f}")
    print(f"{'=' * 80}\n")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Train Protein-Protein Affinity Prediction Model')
    
    parser.add_argument('--data-splits-dir', default=os.path.join(PROJECT_ROOT, 'data'))
    parser.add_argument('--pdb-dir', default=PROJECT_ROOT)
    parser.add_argument('--cache-dir', default=os.path.join(PROJECT_ROOT, 'feature_npz'))
    parser.add_argument('--output-dir', default=os.path.join(PROJECT_ROOT, 'training_results_v2'))
    
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-3)
    parser.add_argument('--dropout-rate', type=float, default=0.1)
    
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'=' * 80}")
    print("TRAINING CONFIG")
    print(f"{'=' * 80}")
    print(f"  batch_size={args.batch_size}, lr={args.learning_rate}, wd={args.weight_decay}")
    print(f"  dropout={args.dropout_rate}, epochs={args.epochs}, seed={args.seed}")
    print(f"  device={args.device}, output_dir={args.output_dir}")
    print(f"  MLP architecture: 2-layer (512->256->1)")
    print(f"  Loss: MSE | Early stopping: Validation MSE Loss")
    print(f"{'=' * 80}\n")
    
    try:
        results = train_model(args)
        return 0
    except Exception as e:
        print(f"\nTraining failed: {str(e)}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
