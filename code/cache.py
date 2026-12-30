import numpy as np
import pandas as pd
import os
import traceback
from tqdm import tqdm
import torch
import gc
from implementation import IMPLEMENTATION_VERSION

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



from npz_cache import Cache


def get_optimal_device():
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    else:
        return torch.device('cpu')


def print_gpu_info(device):
    print("\n" + "="*80)
    if device.type == 'cuda':
        print("GPU ACCELERATION ENABLED")
        print("="*80)
        gpu_id = device.index if device.index is not None else 0
        print(f"GPU Device: {torch.cuda.get_device_name(gpu_id)}")
        
        gpu_properties = torch.cuda.get_device_properties(gpu_id)
        total_memory = gpu_properties.total_memory / 1024**3
        print(f"GPU Memory: {total_memory:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
            reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3
            print(f"Current Memory Usage:")
            print(f"   Allocated: {allocated:.2f} GB")
            print(f"   Reserved: {reserved:.2f} GB")
            print(f"   Free: {total_memory - reserved:.2f} GB")
        
        gpu_count = torch.cuda.device_count()
        if gpu_count > 1:
            print(f"\nAvailable GPUs: {gpu_count}")
            for i in range(gpu_count):
                name = torch.cuda.get_device_name(i)
                mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
                status = "(Current)" if i == gpu_id else ""
                print(f"   GPU {i}: {name} ({mem:.1f} GB) {status}")
    else:
        print("CPU MODE - GPU NOT AVAILABLE")
        print("="*80)
        print("No CUDA-capable GPU detected")
        print("Running on CPU (slower performance)")
    print("="*80 + "\n")


def cleanup_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def monitor_gpu_memory(stage=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        
        if stage:
            print(f"\nGPU Memory [{stage}]:")
        else:
            print(f"\nGPU Memory:")
        print(f"   Allocated: {allocated:.2f} GB")
        print(f"   Reserved: {reserved:.2f} GB")
        print(f"   Peak Allocated: {max_allocated:.2f} GB")


def optimize_for_gpu(device):
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        if torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("TF32 acceleration enabled (Ampere+ GPU detected)")


def main():
    import argparse
    
    try:
        from esm2_feature import ESM2ProteinRepresentationModule
        esm2_available = True
    except ImportError:
        print("Warning: ESM2 not available. ESM2 features will not be cached.")
        esm2_available = False
    
    parser = argparse.ArgumentParser(description='Pre-calculate and cache topology and ESM2 features')
    parser.add_argument('--csv', nargs='+', default=None,
                        help='Input CSV(s); defaults to data/train.csv, data/val.csv, data/test1.csv and data/test2.csv')
    parser.add_argument('--test1-csv', default=None,
                        help='Optional additional CSV (legacy argument)')
    parser.add_argument('--base-dir', default=PROJECT_ROOT)
    parser.add_argument('--cache-dir', default=os.path.join(PROJECT_ROOT, 'feature_npz'))
    parser.add_argument('--interface-cutoff', type=float, default=8.0)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[2.0, 2.5, 3.0, 3.5, 4.0])
    parser.add_argument('--patch-size', type=int, default=128)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--skip-esm2', action='store_true')
    parser.add_argument('--readonly', action='store_true')
    args = parser.parse_args()
    
    csv_paths = list(args.csv or [])
    if args.test1_csv:
        csv_paths.append(args.test1_csv)
    if not csv_paths:
        csv_paths = [os.path.join(PROJECT_ROOT, 'data', name + '.csv')
                     for name in ('train', 'val', 'test1', 'test2')]

    datasets = []
    if not args.readonly:
        for path in csv_paths:
            try:
                df = pd.read_csv(path, dtype={'pdb': str, 'ligand': str, 'receptor': str})
                required = {'pdb', 'pdb_path', 'ligand', 'receptor'}
                missing = required - set(df.columns)
                if missing:
                    raise ValueError(f'Missing required columns: {sorted(missing)}')
                if df.empty:
                    raise ValueError('CSV contains no samples')
                datasets.append((path, df))
            except (OSError, ValueError) as exc:
                parser.error(f'{path}: {exc}')
        if not args.skip_esm2 and not esm2_available:
            parser.error('ESM2 is unavailable. Install the dependencies or explicitly pass --skip-esm2.')

    if args.device == 'auto':
        if esm2_available:
            device = get_optimal_device()
        else:
            device = torch.device('cpu')
    elif args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print_gpu_info(device)
    
    if device.type == 'cuda':
        optimize_for_gpu(device)
    
    print("="*80)
    print("NPZ CACHE - ONE FOLDER PER COMPLEX")
    print("="*80)
    if not args.readonly:
        for path, df in datasets:
            print(f"CSV file: {path} ({len(df)} samples)")
    print(f"Base directory: {args.base_dir}")
    print(f"Cache directory: {args.cache_dir}")
    print(f"Interface cutoff: {args.interface_cutoff} Å")
    print(f"Distance thresholds: {args.thresholds} Å")
    print(f"Patch size: {args.patch_size}")
    print(f"Skip ESM2: {args.skip_esm2}")
    print(f"Device: {device}")
    print("Format: compressed NPZ + JSON metadata, one folder per complex")
    print("="*80)
    
    cache = Cache(cache_dir=args.cache_dir, readonly=args.readonly)
    
    if args.readonly:
        print("\nCache opened in readonly mode - testing access...")
        cache.print_stats()
        size_info = cache.estimate_cache_size()
        print("\nCache Size Estimates:")
        print(f"Topology cache: {size_info['topo_size_mb']:.2f} MB")
        print(f"ESM2 features cache: {size_info['esm2_size_mb']:.2f} MB")
        print(f"Total cache size: {size_info['total_size_mb']:.2f} MB")
        return
    
    from interface_detector import InterfaceDetector
    from simplicial_complex import SimplexBuilder
    
    detector = InterfaceDetector(interface_cutoff=args.interface_cutoff, device=device)
    builder = SimplexBuilder(distance_thresholds=args.thresholds, device=device)
    
    esm2_extractor = None
    if esm2_available and not args.skip_esm2:
        try:
            print(f"\nInitializing ESM2 feature extractor on {device}...")
            esm2_extractor = ESM2ProteinRepresentationModule(
                esm_model_name="esm2_t33_650M_UR50D",
                projection_dim=256,
                num_layers=3,
                num_heads=8,
                device=device
            ).to(device)
            print("ESM2 feature extractor initialized")
            
            if device.type == 'cuda':
                monitor_gpu_memory("After ESM2 Initialization")
        except Exception as e:
            print(f"Error initializing ESM2: {str(e)}")
            traceback.print_exc()
            return 1
    
    total_count = sum(len(df) for _, df in datasets)
    success_count = topo_count = esm2_count = 0

    for path, df in datasets:
        name = os.path.basename(path)
        print(f"\nProcessing {name}: {len(df)} samples")
        split_success = split_topo = split_esm2 = 0
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=name):
            pdb_id = row['pdb']
            try:
                pdb_path = os.path.join(args.base_dir, str(row['pdb_path']))
                if not os.path.isfile(pdb_path):
                    raise FileNotFoundError(f'PDB file not found: {pdb_path}')
                if pd.isna(row['ligand']) or pd.isna(row['receptor']):
                    raise ValueError('Missing ligand or receptor chains')
                ligand_chains = [c.strip() for c in str(row['ligand']).split(',') if c.strip()]
                receptor_chains = [c.strip() for c in str(row['receptor']).split(',') if c.strip()]
                if not ligand_chains or not receptor_chains:
                    raise ValueError('Missing ligand or receptor chains')

                interface_data = detector.detect_interface(pdb_path, ligand_chains, receptor_chains)
                if not interface_data:
                    raise ValueError('Interface detection failed')
                patch_data = detector.select_patch(
                    pdb_path, ligand_chains, receptor_chains,
                    interface_residues=interface_data, patch_size=args.patch_size
                )
                if not patch_data:
                    raise ValueError('Patch selection failed')

                def compute_topology():
                    return builder.build_complex_from_interface(
                        pdb_path, patch_data, ligand_chains, receptor_chains
                    )

                topo_data = cache.get_topology(
                    pdb_path, ligand_chains, receptor_chains,
                    thresholds=args.thresholds, compute_func=compute_topology
                )
                if not topo_data:
                    raise ValueError('Topology features unavailable')
                split_topo += 1

                if not args.skip_esm2:
                    def compute_esm2_features():
                        return esm2_extractor.extract_features(
                            pdb_path, patch_data, ligand_chains, receptor_chains
                        )

                    esm2_features = cache.get_esm2_features(
                        pdb_path, ligand_chains, receptor_chains,
                        patch_size=args.patch_size, compute_func=compute_esm2_features
                    )
                    if esm2_features is None:
                        raise ValueError('ESM2 features unavailable')
                    split_esm2 += 1

                split_success += 1
            except Exception as exc:
                tqdm.write(f"Error in {name}, sample {pdb_id}: {exc}")
            finally:
                if device.type == 'cuda' and (idx + 1) % 50 == 0:
                    cleanup_gpu_memory()

        print(f"\n{name}: {split_success}/{len(df)} complete, "
              f"{split_topo} topology, {split_esm2} ESM2")
        success_count += split_success
        topo_count += split_topo
        esm2_count += split_esm2

    print("\n" + "="*60)
    print("OVERALL PROCESSING SUMMARY")
    print("="*60)
    print(f"Total successfully processed: {success_count}/{total_count} samples")
    print(f"Failed samples: {total_count - success_count}")
    print(f"Total topology features cached: {topo_count}")
    if esm2_extractor is not None:
        print(f"Total ESM2 features cached: {esm2_count}")
    print("="*60)
    
    if device.type == 'cuda':
        monitor_gpu_memory("Final")
    
    cache.print_stats()
    
    size_info = cache.estimate_cache_size()
    print("\nCache Size Estimates:")
    print(f"Topology cache: {size_info['topo_size_mb']:.2f} MB")
    print(f"ESM2 features cache: {size_info['esm2_size_mb']:.2f} MB")
    print(f"Total cache size: {size_info['total_size_mb']:.2f} MB")
    
    if device.type == 'cuda':
        cleanup_gpu_memory()
        print("\nGPU memory cleaned up")

    return 0 if success_count == total_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
