"""Configuration objects for the Peakflo classifier."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EmbeddingConfig:
    """Controls embedding model loading and caching."""

    model_name: str = "all-MiniLM-L6-v2"
    cache_path: Path = Path("embeddings_cache.pkl")
    batch_size: int = 128


@dataclass(frozen=True)
class VendorPriorConfig:
    """Controls the optional vendor prior."""

    enabled: bool = True
    min_records: int = 2
    min_purity: float = 0.80
    weight: float = 0.50


@dataclass(frozen=True)
class HybridModelConfig:
    """Hyperparameters for the hybrid ensemble."""

    enable_stacking: bool = False
    stacking_cv_splits: int = 3
    stacker_c: float = 1.0
    vendor_target_smoothing: float = 15.0
    text_weight: float = 0.70
    embedding_weight: float = 0.30
    vendor_target_weight: float = 0.20
    prototype_weight: float = 0.15
    prototype_temperature: float = 0.10
    rerank_top_k: int = 5
    text_c: float = 3.0
    embedding_c: float = 2.0
    word_max_features: int = 12_000
    char_max_features: int = 12_000
    pattern_max_features: int = 4_000
    max_iter: int = 3_000
    random_state: int = 42
    review_threshold: float = 0.70
    vendor_onehot_min_frequency: int = 3
    confusion_adjust_strength: float = 0.00
    vendor_prior: VendorPriorConfig = field(default_factory=VendorPriorConfig)


@dataclass(frozen=True)
class SplitConfig:
    """Parameters shared across train/test splits."""

    test_size: float = 0.20
    random_state: int = 42
