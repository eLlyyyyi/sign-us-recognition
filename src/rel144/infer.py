"""Classify a presegmented KSL or ASL landmark clip with the final rel144 model."""

import argparse
import json
from pathlib import Path
import unicodedata

import numpy as np

from .features import FEATURE_COUNT, frame_features, prepare_input


def _model(max_frames, num_classes):
    from tensorflow import keras

    layers = keras.layers
    network = [keras.Input((max_frames, FEATURE_COUNT)), layers.Dense(64)]
    for filters in (64, 128, 256):
        network.extend((layers.Conv1D(filters, 3, padding="same"), layers.BatchNormalization(),
                        layers.Activation("relu")))
    network.extend((layers.Bidirectional(layers.LSTM(128)), layers.Dense(128),
                    layers.BatchNormalization(), layers.Activation("relu"), layers.Dropout(0.5),
                    layers.Dense(num_classes, activation="softmax")))
    return keras.Sequential(network)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact(folder, name):
    if Path(name).name != name:
        raise ValueError("Model metadata must reference a filename in the model folder.")
    normalized = unicodedata.normalize("NFC", name)
    matches = [path for path in folder.iterdir()
               if path.is_file() and unicodedata.normalize("NFC", path.name) == normalized]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one local {name!r} in {folder}.")
    return matches[0]


class Rel144Ensemble:
    def __init__(self, model_dir):
        folder = Path(model_dir)
        meta_files = list(folder.glob("*_meta.json"))
        if len(meta_files) != 1:
            raise FileNotFoundError(f"Expected one *_meta.json in {folder}.")
        metadata = _read_json(meta_files[0])
        self.max_frames = int(metadata["max_frames"])
        class_count = int(metadata["num_classes"])
        model_files = metadata["model_files"]
        widths = np.asarray(metadata["shoulder_width"]["fold_fallback_width"], dtype=float)
        if (int(metadata["features"]) != FEATURE_COUNT or self.max_frames < 1 or class_count < 1
                or len(model_files) != 4 or len(set(model_files)) != 4 or widths.shape != (4,)
                or not np.isfinite(widths).all() or np.any(widths <= 0)):
            raise ValueError("Invalid rel144 metadata or missing fold configuration.")
        class_file = Path(metadata["classes_file"]).with_suffix(".json").name
        self.classes = _read_json(_artifact(folder, class_file))
        if (not isinstance(self.classes, list) or len(self.classes) != class_count
                or not all(isinstance(label, str) for label in self.classes)):
            raise ValueError("Class JSON must list all glosses in the model's class order.")
        self.widths = widths
        self.models = []
        for name in model_files:
            model = _model(self.max_frames, class_count)
            model.load_weights(str(_artifact(folder, name)))
            self.models.append(model)

    def predict(self, sequence):
        features, needs_fallback = frame_features(sequence)
        probabilities = []
        for model, width in zip(self.models, self.widths):
            inputs = prepare_input(features, self.max_frames, width if needs_fallback else None)
            probabilities.append(model(inputs[None], training=False).numpy()[0])
        return np.mean(probabilities, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="KSL or ASL model artifact directory")
    parser.add_argument("--landmarks", type=Path, required=True, help="One .npy array with 183 or 291 columns")
    args = parser.parse_args()
    try:
        sequence = np.load(args.landmarks, allow_pickle=False)
        ensemble = Rel144Ensemble(args.model_dir)
        probabilities = ensemble.predict(sequence)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    top_indices = np.argsort(probabilities)[-3:][::-1]
    for index in top_indices:
        print(f"{ensemble.classes[index]}\t{probabilities[index]:.4f}")


if __name__ == "__main__":
    main()
