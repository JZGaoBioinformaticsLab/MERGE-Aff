"""Portable per-complex NPZ features, with inspectable JSON and CSV metadata."""
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from implementation import IMPLEMENTATION_VERSION

FORMAT_VERSION = 'MERGEAff_npz_v1'
DEFAULT_THRESHOLDS = [2.0, 2.5, 3.0, 3.5, 4.0]
SCALE_FIELDS = ('simplex_0', 'simplex_1', 'features_0', 'features_1', 'adj_0',
                'adj_1', 'upper_degree_0', 'lower_degree_1', 'num_0', 'num_1')
INDEX_FIELDS = ('entry_id', 'pdb_id', 'ligand_chains', 'receptor_chains',
                'relative_folder', 'source_pdb_sha256', 'valid_residues')


@lru_cache(maxsize=4096)
def _source_digest(path, size, modified_ns):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.', suffix='.tmp',
                                     delete=False, encoding='utf-8') as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _atomic_npz(path, arrays):
    for name, value in arrays.items():
        if np.asarray(value).dtype.hasobject:
            raise TypeError(f'{name}: object arrays and pickle are not allowed')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


class Cache:
    """One complex/partner configuration per folder; writers run serially."""

    def __init__(self, cache_dir='./feature_npz', readonly=False):
        self.cache_dir = str(cache_dir)
        self.root = Path(cache_dir)
        self.readonly = readonly
        if (self.root / 'data.mdb').exists():
            raise ValueError('LMDB cache is not NPZ. Preserve it and migrate into a new feature_npz directory.')
        marker = self.root / 'cache_format.json'
        expected = {'format_version': FORMAT_VERSION, 'implementation_version': IMPLEMENTATION_VERSION}
        if marker.exists():
            metadata = json.loads(marker.read_text())
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError('Incompatible NPZ cache format or feature implementation')
        elif readonly:
            raise FileNotFoundError(f'Missing NPZ cache manifest: {marker}')
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise ValueError('Unrecognized nonempty cache directory; choose a new feature_npz directory')
            self.root.mkdir(parents=True, exist_ok=True)
            _atomic_json(marker, expected)
        self._index_rows = {}
        if (self.root / 'index.csv').exists():
            with (self.root / 'index.csv').open(newline='') as stream:
                self._index_rows = {row['entry_id']: row for row in csv.DictReader(stream) if row.get('entry_id')}
        if not readonly:
            # Recover the index if a previous process stopped after entry commit.
            self._rebuild_index()

    def _identity(self, pdb_file, ligand_chains, receptor_chains):
        path = Path(pdb_file).resolve()
        stat = path.stat()
        digest = _source_digest(str(path), stat.st_size, stat.st_mtime_ns)
        value = {'implementation_version': IMPLEMENTATION_VERSION, 'pdb_id': path.stem,
                 'source_pdb_sha256': digest, 'ligand_chains': sorted(ligand_chains),
                 'receptor_chains': sorted(receptor_chains)}
        key = json.dumps(value, sort_keys=True, separators=(',', ':'))
        fingerprint = hashlib.sha256(key.encode()).hexdigest()[:16]
        safe = lambda text: re.sub(r'[^A-Za-z0-9_.-]', '-', text)[:48] or 'none'
        entry_id = (f'{safe(path.stem)}_L-{safe("-".join(sorted(ligand_chains)))}'
                    f'_R-{safe("-".join(sorted(receptor_chains)))}')
        value.update(entry_id=entry_id, entry_fingerprint=fingerprint, source_pdb=str(path))
        return value

    def entry_directory(self, pdb_file, ligand_chains, receptor_chains):
        return self.root / self._identity(pdb_file, ligand_chains, receptor_chains)['entry_id']

    def generate_topo_key(self, pdb_file, ligand_chains, receptor_chains, thresholds):
        value = self._identity(pdb_file, ligand_chains, receptor_chains)
        return value['entry_id'] + '|' + value['source_pdb_sha256'] + '|topology|' + json.dumps(sorted(float(t) for t in thresholds))

    def generate_esm2_key(self, pdb_file, ligand_chains, receptor_chains, patch_size=128):
        value = self._identity(pdb_file, ligand_chains, receptor_chains)
        return value['entry_id'] + '|' + value['source_pdb_sha256'] + f'|esm2|patch{patch_size}'

    @staticmethod
    def _same_identity(metadata, identity):
        return bool(metadata) and all(metadata.get(key) == identity.get(key) for key in (
            'implementation_version', 'pdb_id', 'source_pdb_sha256', 'ligand_chains', 'receptor_chains'
        ))

    def _prepare_entry(self, identity):
        folder = self.root / identity['entry_id']
        metadata = self._metadata(folder)
        if metadata and not self._same_identity(metadata, identity):
            raise FileExistsError(f'{folder}: same directory name refers to a different source or chain combination; use a new cache directory')
        if not metadata:
            _atomic_json(folder / 'metadata.json', dict(identity, format_version=FORMAT_VERSION, complete=False))
        return folder

    def _metadata(self, folder):
        path = folder / 'metadata.json'
        if not path.exists():
            return {}
        value = json.loads(path.read_text())
        if value.get('format_version') != FORMAT_VERSION or value.get('implementation_version') != IMPLEMENTATION_VERSION:
            raise ValueError(f'Incompatible entry metadata: {path}')
        return value

    def _update_metadata(self, identity, **updates):
        folder = self._prepare_entry(identity)
        value = self._metadata(folder)
        value.update(identity)
        value.update(format_version=FORMAT_VERSION, **updates)
        value['complete'] = bool(value.get('topology_complete') and value.get('esm2_complete'))
        _atomic_json(folder / 'metadata.json', value)
        if value['complete']:
            self._index_rows[value['entry_id']] = self._index_row(value)
            self._write_index()

    @staticmethod
    def _index_row(value):
        return {'entry_id': value['entry_id'], 'pdb_id': value['pdb_id'],
                'ligand_chains': ','.join(value['ligand_chains']),
                'receptor_chains': ','.join(value['receptor_chains']),
                'relative_folder': value['entry_id'],
                'source_pdb_sha256': value['source_pdb_sha256'],
                'valid_residues': value.get('valid_residues', '')}

    def _write_index(self):
        path = self.root / 'index.csv'
        with tempfile.NamedTemporaryFile(mode='w', dir=self.root, prefix='.', suffix='.tmp',
                                         delete=False, encoding='utf-8', newline='') as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
            writer.writeheader()
            writer.writerows(self._index_rows[key] for key in sorted(self._index_rows))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)

    def _rebuild_index(self):
        self._index_rows = {}
        for path in self.root.glob('*/metadata.json'):
            value = self._metadata(path.parent)
            if value.get('complete') and all((path.parent / name).is_file() for name in ['topology.npz', 'esm2.npz']):
                self._index_rows[value['entry_id']] = self._index_row(value)
        self._write_index()

    def has_features(self, pdb_file, ligand_chains, receptor_chains):
        identity = self._identity(pdb_file, ligand_chains, receptor_chains)
        folder = self.root / identity['entry_id']
        value = self._metadata(folder)
        return (self._same_identity(value, identity) and bool(value.get('complete')) and value.get('patch_size') == 128
                and value.get('distance_thresholds') == DEFAULT_THRESHOLDS
                and (folder / 'topology.npz').is_file() and (folder / 'esm2.npz').is_file())

    def cache_topology(self, pdb_file, ligand_chains, receptor_chains, topo_data, thresholds):
        if self.readonly:
            raise PermissionError('Cannot write a read-only NPZ cache')
        identity = self._identity(pdb_file, ligand_chains, receptor_chains)
        arrays = {'scales': np.asarray(topo_data['scales'], dtype=np.float64),
                  'distances': np.asarray(topo_data['distances']),
                  'chain_ids': np.asarray(topo_data['chain_ids'], dtype=str),
                  'chain_types': np.asarray(topo_data['chain_types'], dtype=str)}
        ids = topo_data.get('residue_ids', [])
        arrays['residue_chain_ids'] = np.asarray([r[0] for r in ids], dtype=str)
        arrays['residue_numbers'] = np.asarray([r[1] for r in ids], dtype=np.int64)
        arrays['residue_insertion_codes'] = np.asarray([r[2] for r in ids], dtype=str)
        for threshold in topo_data['scales']:
            scale = f'scale_{threshold}'
            for field in SCALE_FIELDS:
                value = topo_data[scale][field]
                if field.startswith('simplex_'):
                    value = np.asarray(value, dtype=np.int64)
                    if field == 'simplex_1':
                        value = value.reshape(-1, 2)
                arrays[f'{scale}__{field}'] = np.asarray(value)
        folder = self._prepare_entry(identity)
        _atomic_npz(folder / 'topology.npz', arrays)
        self._update_metadata(identity, topology_complete=True,
                              distance_thresholds=[float(t) for t in thresholds],
                              topology_residue_ids=[list(r) for r in ids],
                              topology_arrays={k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()})

    def cache_esm2_features(self, pdb_file, ligand_chains, receptor_chains, esm2_features, patch_size=128):
        if self.readonly:
            raise PermissionError('Cannot write a read-only NPZ cache')
        if hasattr(esm2_features, 'detach'):
            esm2_features = esm2_features.detach().cpu().numpy()
        features = np.asarray(esm2_features)
        if features.ndim != 2 or features.shape[0] != patch_size or not np.isfinite(features).all():
            raise ValueError('Invalid ESM2 feature matrix')
        mask = np.any(features != 0, axis=-1)
        identity = self._identity(pdb_file, ligand_chains, receptor_chains)
        folder = self._prepare_entry(identity)
        existing = self._metadata(folder)
        residue_ids = existing.get('topology_residue_ids', [])
        ordered_ids = sorted(residue_ids, key=lambda item: (item[0], item[1], item[2]))
        if residue_ids and len(residue_ids) != int(mask.sum()):
            raise ValueError('ESM2 valid residue count differs from topology residue count')
        _atomic_npz(folder / 'esm2.npz', {'features': features, 'residue_mask': mask})
        self._update_metadata(identity, esm2_complete=True, patch_size=patch_size,
                              valid_residues=int(mask.sum()), esm2_shape=list(features.shape),
                              esm2_residue_ids=ordered_ids,
                              esm2_model='facebook/esm2_t33_650M_UR50D',
                              esm2_row_order='sorted chain ID, then (residue number, insertion code)')
        return esm2_features

    def get_topology(self, pdb_file, ligand_chains, receptor_chains, thresholds=None, compute_func=None):
        thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds
        identity = self._identity(pdb_file, ligand_chains, receptor_chains)
        folder = self.root / identity['entry_id']
        metadata = self._metadata(folder)
        if (self._same_identity(metadata, identity) and metadata.get('topology_complete') and
                metadata.get('distance_thresholds') == [float(t) for t in thresholds] and
                (folder / 'topology.npz').exists()):
            with np.load(folder / 'topology.npz', allow_pickle=False) as archive:
                data = {'scales': archive['scales'].tolist(), 'distances': archive['distances'],
                        'chain_ids': archive['chain_ids'].tolist(), 'chain_types': archive['chain_types'].tolist(),
                        'residue_ids': list(zip(archive['residue_chain_ids'].tolist(),
                                                archive['residue_numbers'].tolist(),
                                                archive['residue_insertion_codes'].tolist()))}
                for threshold in data['scales']:
                    scale = f'scale_{threshold}'
                    data[scale] = {}
                    for field in SCALE_FIELDS:
                        value = archive[f'{scale}__{field}']
                        if field == 'simplex_0':
                            value = value.tolist()
                        elif field == 'simplex_1':
                            value = [tuple(pair) for pair in value.tolist()]
                        elif field.startswith('num_'):
                            value = int(value)
                        data[scale][field] = value
            return data
        if compute_func is not None:
            data = compute_func()
            if data and not self.readonly:
                self.cache_topology(pdb_file, ligand_chains, receptor_chains, data, thresholds)
            return data
        return {}

    def get_esm2_features(self, pdb_file, ligand_chains, receptor_chains, patch_size=128, compute_func=None):
        identity = self._identity(pdb_file, ligand_chains, receptor_chains)
        folder = self.root / identity['entry_id']
        metadata = self._metadata(folder)
        if self._same_identity(metadata, identity) and metadata.get('esm2_complete') and metadata.get('patch_size') == patch_size and (folder / 'esm2.npz').exists():
            with np.load(folder / 'esm2.npz', allow_pickle=False) as archive:
                return archive['features']
        if compute_func is not None:
            features = compute_func()
            if features is not None and not self.readonly:
                self.cache_esm2_features(pdb_file, ligand_chains, receptor_chains, features, patch_size)
            return features
        return None

    def close(self):
        pass  # NPZ handles are opened per read and immediately closed.

    def print_stats(self):
        metadata = [self._metadata(p.parent) for p in self.root.glob('*/metadata.json')]
        print(f'NPZ cache: {self.root}; entries={len(metadata)}, complete={sum(bool(v.get("complete")) for v in metadata)}')

    def estimate_cache_size(self):
        sizes = {'topo_size_mb': 0.0, 'esm2_size_mb': 0.0, 'total_size_mb': 0.0}
        for field, filename in [('topo_size_mb', 'topology.npz'), ('esm2_size_mb', 'esm2.npz')]:
            sizes[field] = sum(p.stat().st_size for p in self.root.glob('*/' + filename)) / 1024**2
        sizes['total_size_mb'] = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file()) / 1024**2
        return sizes
