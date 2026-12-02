"""Prepare the attributed Dry Bean cache from the UCI ARFF table."""

import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import arff


def main():
    root = Path(__file__).resolve().parents[1] / 'data' / 'dry_bean'
    root.mkdir(parents=True, exist_ok=True)
    processed = root / 'dataset.npz'
    manifest = root / 'provenance.json'
    if processed.exists() or manifest.exists():
        record = json.loads(manifest.read_text(encoding='utf-8'))
        if hashlib.sha256(processed.read_bytes()).hexdigest() != record['processed_sha256']:
            raise ValueError(f'Dry Bean cache checksum mismatch: {processed}')
        print('Using verified offline Dry Bean cache:', record['n_samples'], record['n_features'])
        return

    url = 'https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip'
    cache = root / 'source.zip'
    if cache.exists():
        raw = cache.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
        cache.write_bytes(raw)
    with ZipFile(io.BytesIO(raw)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith('.arff'))
        table, _ = arff.loadarff(io.StringIO(archive.read(name).decode('utf-8-sig')))
    columns = table.dtype.names
    x = np.column_stack([table[c].astype(float) for c in columns[:-1]])
    labels, y = np.unique(table[columns[-1]].astype(str), return_inverse=True)
    if x.shape != (13611, 16) or len(labels) != 7:
        raise ValueError(f'Unexpected Dry Bean table: {x.shape}, {len(labels)} classes')

    np.savez_compressed(processed, x=x, y=y.astype(np.int32), classes=labels)
    record = {
        'name': 'Dry Bean',
        'url': url,
        'doi': '10.24432/C50S4B',
        'license': 'CC BY 4.0',
        'attribution': 'Koklu and Ozkan (2020), UCI Machine Learning Repository',
        'source_archive_sha256': hashlib.sha256(raw).hexdigest(),
        'processed_sha256': hashlib.sha256(processed.read_bytes()).hexdigest(),
        'arff_member': name,
        'n_samples': len(x),
        'n_features': x.shape[1],
        'classes': labels.tolist(),
    }
    manifest.write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(x.shape, labels)


if __name__ == '__main__':
    main()
