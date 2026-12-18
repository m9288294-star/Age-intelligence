"""Fine-tune a bundled Keras age-regression head on labeled UTKFace photos.

The convolutional encoder stays frozen. Training uses NumPy/SciPy so it does
not need TensorFlow. The output is a standard Keras archive for the web app.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import h5py
import numpy as np
from scipy.optimize import minimize

from age_cnn import LAYER_NAMES, encode, predict, read_weights
from age_pipeline import FaceNotUsable, InvalidImage, crop_face, decode_image, make_detector

AGE_BANDS = ((0, 12), (13, 19), (20, 34), (35, 49), (50, 64), (65, 116))


def export_model(source, target, head):
    if source.resolve() == target.resolve():
        raise ValueError('Refusing to overwrite the original model.')
    if target.suffix != '.keras':
        raise ValueError('The output model must use the .keras suffix.')
    temporary = target.with_suffix('.keras.tmp')
    with ZipFile(source) as original:
        payload = io.BytesIO(original.read('model.weights.h5'))
        with h5py.File(payload, 'r+') as h5:
            for name, weights in zip(LAYER_NAMES[-2:], head, strict=True):
                for i, values in enumerate(weights):
                    if not np.isfinite(values).all():
                        raise ValueError('Head contains non-finite weights.')
                    h5[f'layers/{name}/vars/{i}'][...] = values
            if 'optimizer' in h5:
                del h5['optimizer']
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as result:
            for name in original.namelist():
                if name == 'model.weights.h5':
                    values = payload.getvalue()
                elif name == 'config.json':
                    config = json.loads(original.read(name))
                    config['compile_config'] = None  # Do not retain stale training state.
                    values = json.dumps(config).encode()
                else:
                    values = original.read(name)
                result.writestr(name, values)
    temporary.replace(target)


def image_files(path):
    if path.is_dir():
        for item in sorted(path.rglob('*.jpg')):
            if item.is_file():
                yield item.name, item.read_bytes()
        return
    with tarfile.open(path, mode='r|gz') as archive:
        try:
            for item in archive:
                if item.isfile() and item.name.lower().endswith('.jpg'):
                    with archive.extractfile(item) as stream:
                        yield Path(item.name).name, stream.read()
        except (tarfile.ReadError, EOFError) as error:
            print(f'Archive ended early; proceeding with fully readable entries: {error}', flush=True)


def encoder_input(image):
    return cv2.resize(image.astype(np.float32), (128, 128), interpolation=cv2.INTER_LINEAR) / np.float32(255)


def collect(path, params):
    features, ages, ids = [], [], []
    exact = set()
    rejected = 0
    detector = make_detector('yunet')
    for filename, contents in image_files(path):
        label = re.match(r'(\d+)_([01])_([0-4])_', filename)
        if not label or not 0 <= int(label[1]) <= 116:
            continue
        digest = hashlib.sha256(contents).hexdigest()
        if digest in exact:
            continue
        exact.add(digest)
        try:
            rgb = decode_image(contents)
            face = crop_face(rgb, detector.detect(rgb))
        except (InvalidImage, FaceNotUsable):
            rejected += 1
            continue
        features.append(encode(encoder_input(face), params))
        ages.append(int(label[1]))
        ids.append(digest[:16])
        if len(features) % 300 == 0:
            print(f'Encoded {len(features)} photos', flush=True)
    if not features:
        raise ValueError('No readable, single-face UTKFace images found.')
    return np.asarray(features), np.asarray(ages), np.asarray(ids), rejected


def split(ages, seed):
    rng = np.random.default_rng(seed)
    group = np.digitize(ages, [band[0] for band in AGE_BANDS[1:]])
    splits = [[], [], []]
    for i in range(len(AGE_BANDS)):
        indices = rng.permutation(np.flatnonzero(group == i))
        hold = int(round(len(indices) * 0.2))
        if hold < 1 or len(indices) - hold * 2 < 1:
            raise ValueError(f'Not enough examples in age band {AGE_BANDS[i]}.')
        for output, selected in zip(splits, (indices[2 * hold:], indices[:hold], indices[hold:2 * hold]), strict=True):
            output.extend(selected)
    return tuple(np.asarray(output, dtype=np.int64) for output in splits), group


def train_head(features, ages, groups, original, strength, tune_hidden, balance):
    (kernel, hidden_bias), (output_kernel, intercept) = original
    x = features.astype(np.float64)
    y = ages.astype(np.float64)
    group_frequency = np.bincount(groups)[groups]
    weights = group_frequency.astype(np.float64) ** (-balance)
    weights /= weights.sum()
    # Optimize deltas in units of each channel's typical magnitude.
    x_scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 0.1)
    hidden_x = np.column_stack((x / x_scale, np.ones(len(x))))
    original_z = x @ kernel + hidden_bias
    z0 = np.maximum(original_z, 0)
    z_scale = np.maximum(np.sqrt(np.mean(z0 * z0, axis=0)), 0.5)
    v0 = output_kernel.ravel().astype(np.float64)
    b0 = float(intercept[0])
    hidden_size = kernel.shape[1]
    n_parameters = hidden_size + 1 + (hidden_x.shape[1] * hidden_size if tune_hidden else 0)
    delta = 6.0

    def decompose(theta):
        v = v0 + theta[:hidden_size] / z_scale
        b = b0 + theta[hidden_size]
        shift = theta[hidden_size + 1:].reshape(hidden_x.shape[1], hidden_size) if tune_hidden else None
        return v, b, shift

    def objective(theta):
        v, b, shift = decompose(theta)
        z = original_z + hidden_x @ shift if tune_hidden else original_z
        h = np.maximum(z, 0) if tune_hidden else z0
        residual = h @ v + b - y
        delta_norm = np.sqrt(1 + (residual / delta) ** 2)
        residual_grad = weights * residual / delta_norm
        loss = weights @ (delta ** 2 * (delta_norm - 1)) + 0.5 * strength * (theta @ theta)
        grad = np.empty_like(theta)
        grad[:hidden_size] = (h.T @ residual_grad) / z_scale
        grad[hidden_size] = residual_grad.sum()
        if tune_hidden:
            grad[hidden_size + 1:] = (hidden_x.T @ ((residual_grad[:, None] * v) * (z > 0))).ravel()
        return loss, grad + strength * theta

    fit = minimize(objective, np.zeros(n_parameters), jac=True, method='L-BFGS-B',
                   options={'maxiter': 180, 'maxcor': 12, 'ftol': 1e-9})
    if not np.isfinite(fit.fun) or fit.status not in (0, 1):
        raise RuntimeError(f'Head optimization failed: {fit.message}')
    v, b, shift = decompose(fit.x)
    if tune_hidden:
        kernel = kernel + shift[:-1] / x_scale[:, None]
        hidden_bias = hidden_bias + shift[-1]
    return ((kernel.astype('float32'), hidden_bias.astype('float32')),
            (v[:, None].astype('float32'), np.asarray([b], dtype='float32')))


def metrics(targets, ages, groups):
    accepted = np.isfinite(targets) & (targets >= 0) & (targets <= 116)
    # Invalid predictions are rejected by the web API, not silently corrected.
    errors = np.where(accepted, np.abs(targets - ages), 116.0)
    return {
        'n': len(ages), 'valid_predictions': int(accepted.sum()), 'mae': float(errors.mean()),
        'median_absolute_error': float(np.median(errors)), 'within_5_years': int((errors <= 5).sum()),
        'within_10_years': int((errors <= 10).sum()),
        'band_mae': [float(errors[groups == i].mean()) for i in range(len(AGE_BANDS))],
        'band_n': [int((groups == i).sum()) for i in range(len(AGE_BANDS))],
    }


def validation_score(metrics_row):
    return (metrics_row['mae'] + np.mean(metrics_row['band_mae'])) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='UTKFace folder or .tar.gz archive.')
    parser.add_argument('--base', type=Path, default=Path('moddel.keras'))
    parser.add_argument('--output', type=Path, default=Path('age-trained.keras'))
    parser.add_argument('--cache', type=Path, help='Optional cache of image embeddings; do not reuse for a different source.')
    parser.add_argument('--seed', default=35, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    params = read_weights(args.base)
    source_hash = hashlib.sha256(args.base.read_bytes()).hexdigest()
    original = params[-2:]
    if args.cache and args.cache.exists():
        with np.load(args.cache, allow_pickle=False) as cache:
            if cache['source_hash'].item() != source_hash or cache['dataset'].item() != str(args.dataset.resolve()):
                raise ValueError('Embedding cache does not match the base model and dataset path.')
            x, y, ids, rejected = (cache[key] for key in ('x', 'y', 'ids', 'rejected'))
    else:
        x, y, ids, rejected = collect(args.dataset, params[:4])
        if args.cache:
            np.savez_compressed(args.cache, x=x, y=y, ids=ids, rejected=rejected, source_hash=source_hash,
                                dataset=str(args.dataset.resolve()))
    (train, val, test), groups = split(y, args.seed)
    print(f'Train/validation/test: {len(train)}/{len(val)}/{len(test)}', flush=True)
    baseline = predict(x, original)
    trials = []
    best = None
    probe = encode(np.zeros((128, 128, 3), dtype=np.float32), params[:4])
    for tune_hidden in (False, True):
        for strength in (0.2, 2.0, 12.0):
            for balance in (0.0, 0.50):
                head = train_head(x[train], y[train], groups[train], original, strength, tune_hidden, balance)
                prediction = predict(x, head)
                row = metrics(prediction[val], y[val], groups[val])
                config = {'train_both_dense_layers': tune_hidden, 'regularization': strength, 'age_band_balance': balance}
                score = validation_score(row)
                # The app probes a black image at startup. Reject candidates that make that probe invalid.
                ready = 0 <= predict(probe[None], head)[0] <= 116
                trials.append({'configuration': config, 'validation': row, 'score': score, 'startup_probe_ok': bool(ready)})
                print(config, 'validation score', round(score, 4), 'probe', ready, flush=True)
                if ready and (best is None or score < best[0]):
                    best = score, config, head, prediction, row
    if best is None:
        raise RuntimeError('No fine-tuned candidate passed the startup probe.')
    _, config, head, prediction, val_metrics = best
    export_model(args.base, args.output, head)
    restored = read_weights(args.output)
    for before, after in zip(params[:4], restored[:4], strict=True):
        for first, second in zip(before, after, strict=True):
            np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(predict(x, restored[-2:]), prediction, rtol=0, atol=1e-5)
    report = {'seed': args.seed, 'data': {'usable': len(y), 'invalid_or_face_rejected': int(rejected),
              'train': len(train), 'validation': len(val), 'test': len(test)}, 'age_bands': AGE_BANDS,
              'configuration': config, 'validation_baseline': metrics(baseline[val], y[val], groups[val]),
              'validation_trained': val_metrics, 'test_baseline': metrics(baseline[test], y[test], groups[test]),
              'test_trained': metrics(prediction[test], y[test], groups[test]), 'all_trials': trials}
    args.output.with_suffix('.metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with args.output.with_suffix('.predictions.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['sample_digest', 'label_age', 'original_estimate', 'trained_estimate'])
        for i in test:
            writer.writerow([ids[i], int(y[i]), round(float(baseline[i]), 3), round(float(prediction[i]), 3)])
    print(json.dumps({key: value for key, value in report.items() if key != 'all_trials'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
