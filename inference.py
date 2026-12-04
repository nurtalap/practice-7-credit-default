"""Model artifact identity and probability scoring shared by both entry points."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
from pathlib import Path

import joblib
import pandas as pd


@dataclass(frozen=True)
class ScoringModel:
    model: object
    version: str

    @property
    def features(self):
        return list(self.model.feature_names_in_)

    def probabilities(self, rows):
        inputs = pd.DataFrame(rows, columns=self.features)
        positive_class = list(self.model.classes_).index(1)
        return self.model.predict_proba(inputs)[:, positive_class]


def decode_model(artifact):
    bundle = joblib.load(io.BytesIO(artifact))
    version = "sha256-" + hashlib.sha256(artifact).hexdigest()
    return ScoringModel(bundle["model"], version)


@lru_cache(maxsize=1)
def _cached_model(path, fingerprint):
    return decode_model(path.read_bytes())


def load_model(path: Path):
    stat = path.stat()
    return _cached_model(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
