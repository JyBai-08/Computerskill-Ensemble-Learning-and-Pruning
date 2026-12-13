"""Prepare frozen classification-pool predictions for selected datasets and splits."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from pool_ensemble.data import load_data, predictions, split_indices, train_pool

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'pen_digits'
CASES = ROOT / 'data' / 'pools'
DATASET_NAMES = {
    'breast_cancer': 'Breast Cancer',
    'dry_bean': 'Dry Bean',
    'pen_digits': 'Pen Digits',
}
DATASETS = tuple(DATASET_NAMES)
URL = 'https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip'


def load_pen_digits():
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / 'dataset.npz'
    manifest = DATA / 'provenance.json'
    if cache.exists() or manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        if hashlib.sha256(cache.read_bytes()).hexdigest() != meta['processed_sha256']:
            raise ValueError('Pen Digits cache checksum mismatch')
        with np.load(cache) as z:
            return z['x'], z['y'], int(z['official_train_size'])
    archive = DATA / 'source.zip'
    raw = archive.read_bytes() if archive.exists() else urlopen(URL, timeout=60).read()
    with ZipFile(io.BytesIO(raw)) as z:
        train, test = [
            np.loadtxt(
                io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(suffix)))),
                delimiter=',',
                dtype=np.int32,
            )
            for suffix in ('pendigits.tra', 'pendigits.tes')
        ]
    if train.shape != (7494, 17) or test.shape != (3498, 17):
        raise ValueError(f'Unexpected Pen Digits train/test shapes: {train.shape}, {test.shape}')
    data = np.concatenate((train, test))
    x, y = data[:, :-1].astype(float), data[:, -1]
    np.savez_compressed(cache, x=x, y=y, official_train_size=len(train))
    manifest.write_text(
        json.dumps(
            {
                'name': 'Pen-Based Recognition of Handwritten Digits',
                'url': URL,
                'doi': '10.24432/C5MG6K',
                'license': 'CC BY 4.0',
                'attribution': 'E. Alpaydin and F. Alimoglu (1996), UCI Machine Learning Repository',
                'source_sha256': hashlib.sha256(raw).hexdigest(),
                'processed_sha256': hashlib.sha256(cache.read_bytes()).hexdigest(),
                'official_train_size': len(train),
                'official_test_size': len(test),
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    return x, y, len(train)


def frozen_path(dataset, pool, seed, directory=None):
    folder = CASES if directory is None else directory
    path = folder / f'{dataset}__{pool}__{seed}' / 'predictions.npz'
    if not path.is_file():
        raise FileNotFoundError(f'Missing model pool {path}. Run python -m experiments.prepare_pools.')
    return path


def fit_pool_predictions(x, y, train, validation, test, pool, seed):
    models, _ = train_pool(x, y, train, pool, 100, seed)
    return models, predictions(models, x[validation]), predictions(models, x[test])


def prepare(dataset, pools=('bagging', 'heterogeneous'), seeds=range(2026, 2031), *, output=None):
    if dataset == 'pen_digits':
        x, y, official_train_size = load_pen_digits()
    else:
        x, y = load_data(dataset)
    for pool in pools:
        for seed in seeds:
            folder = (CASES if output is None else output) / f'{dataset}__{pool}__{seed}'
            path = folder / 'predictions.npz'
            manifest = folder / 'build.json'
            if path.exists() or manifest.exists():
                expected = json.loads(manifest.read_text(encoding='utf-8'))['prediction_sha256']
                if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Frozen prediction checksum mismatch: {path}')
                continue
            if dataset == 'pen_digits':
                train, val = train_test_split(
                    np.arange(official_train_size),
                    test_size=0.25,
                    stratify=y[:official_train_size],
                    random_state=seed,
                )
                test = np.arange(official_train_size, len(y))
            else:
                train, val, test = split_indices(y, seed)
            start = perf_counter()
            _, val_predictions, test_predictions = fit_pool_predictions(x, y, train, val, test, pool, seed)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                val_predictions=val_predictions,
                val_labels=y[val],
                test_predictions=test_predictions,
                test_labels=y[test],
                train_indices=train,
                val_indices=val,
                test_indices=test,
            )
            wall = perf_counter() - start
            manifest.write_text(
                json.dumps(
                    {
                        'train_predict_seconds': wall,
                        'prediction_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
                + '\n',
                encoding='utf-8',
            )
            print(f'{folder.name}: {wall:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets_arg = parser.add_mutually_exclusive_group()
    datasets_arg.add_argument(
        '--all-pools', action='store_true', help='Also prepare Breast Cancer and Dry Bean'
    )
    datasets_arg.add_argument('--datasets', nargs='+', choices=DATASETS)
    parser.add_argument(
        '--pools',
        nargs='+',
        choices=('bagging', 'heterogeneous'),
        default=('bagging', 'heterogeneous'),
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=range(2026, 2031))
    parser.add_argument(
        '--output', type=Path, help='Write independently trained pools to this directory'
    )
    args = parser.parse_args()
    datasets = args.datasets or (DATASETS if args.all_pools else ('pen_digits',))
    with threadpool_limits(limits=1):
        for dataset in datasets:
            prepare(dataset, args.pools, args.seeds, output=args.output)


if __name__ == '__main__':
    main()
