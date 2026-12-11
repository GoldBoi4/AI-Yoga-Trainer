"""Train the original dense classifier architecture on authorized landmark arrays."""
import argparse
from pathlib import Path
import numpy as np


def load_data(folder):
    xs, ys, labels = [], [], []
    for path in sorted(folder.glob('*.npy')):
        if path.stem == 'labels':
            continue
        a = np.load(path, allow_pickle=False)
        if a.ndim != 2 or a.shape[1] != 66 or not len(a) or not np.isfinite(a).all():
            raise ValueError(f'Invalid landmark array: {path.name}')
        xs.append(a.astype(np.float32))
        ys.extend([len(labels)] * len(a))
        labels.append(path.stem.strip())
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError('Provide at least two distinct class arrays')
    return np.concatenate(xs), np.asarray(ys), np.asarray(labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('--output', type=Path, default=Path('models'))
    p.add_argument('--epochs', type=int, default=80)
    args = p.parse_args()
    from tensorflow import keras
    x, y, labels = load_data(args.data)
    keras.utils.set_random_seed(42)
    model = keras.Sequential([keras.Input(shape=(66,)), keras.layers.Dense(128, activation='tanh'), keras.layers.Dense(64, activation='tanh'), keras.layers.Dense(len(labels), activation='softmax')])
    model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x, y, epochs=args.epochs, shuffle=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / 'model.keras')
    np.save(args.output / 'labels.npy', labels)
    print('Training metrics are not independent evaluation results.')

if __name__ == '__main__':
    main()
