"""Feature engineering utilities."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from .config import EmbeddingConfig

TEXT_FEATURE_COL = "text_clean"
TEXT_PATTERN_COL = "text_pattern"
AMOUNT_FEATURE_COLUMNS = ["amount_log", "amount_abs_log", "is_negative", "is_zero"]
DOMAIN_FEATURE_COLUMNS = ["signal_allocation", "signal_prepaid", "signal_entity_suffix", "amount_bucket"]


def amount_feature_columns() -> list[str]:
    """Return the amount feature column names in model order."""

    return AMOUNT_FEATURE_COLUMNS.copy()


def clean_text(text: object) -> str:
    """Normalize short expense text while preserving useful tokens."""

    if pd.isna(text):
        return ""

    cleaned = str(text).strip()
    if cleaned == "":
        return ""

    cleaned = re.sub(r"^\d{4}\s+", "", cleaned)
    cleaned = re.sub(r"\b\d{4}\b", "", cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[_\-]+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s()/&.,]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def combine_text_fields(row: pd.Series) -> str:
    """Merge item name and description without duplicating identical text."""

    item_name = clean_text(row.get("itemName"))
    item_description = clean_text(row.get("itemDescription"))
    if item_description and item_description != item_name:
        return f"{item_name} | {item_description}"
    return item_name


def build_text_pattern(text: str) -> str:
    """Generate a pattern-preserving normalization of expense text."""

    if not text:
        return ""

    pattern = text
    pattern = re.sub(r"\b\d{2,4}\s*[-/]\s*\d{2,4}\b", " billing_period ", pattern)
    pattern = re.sub(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\b", " month ", pattern)
    pattern = re.sub(r"\bq[1-4]\b", " quarter ", pattern)
    pattern = re.sub(r"\b\d{5,}\b", " long_num ", pattern)
    pattern = re.sub(r"\b\d+\b", " num ", pattern)
    pattern = re.sub(r"\bsgd\b", " currency_sgd ", pattern)
    pattern = re.sub(r"\b(?:monthly|annual|yearly|quarterly|weekly)\b", " billing_cycle ", pattern)
    pattern = re.sub(
        r"\b(?:subscription|license|licence|renewal|tool|software|saas)\b",
        " recurring_software ",
        pattern,
    )
    pattern = re.sub(
        r"\b(?:ads|advertising|campaign|media|display|marketing)\b",
        " marketing_signal ",
        pattern,
    )
    pattern = re.sub(
        r"\b(?:employee|payroll|salary|bonus|cpf|benefit|training)\b",
        " people_cost ",
        pattern,
    )
    pattern = re.sub(
        r"\b(?:rent|lease|deposit|office|branch)\b",
        " premises_signal ",
        pattern,
    )
    pattern = re.sub(
        r"\b(?:travel|flight|hotel|taxi|grab|transport)\b",
        " travel_signal ",
        pattern,
    )
    pattern = re.sub(r"\s+", " ", pattern).strip()
    return pattern


def _add_domain_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Extract domain-specific binary features for high-confusion accounting categories.

    These target the 132098/134001/611202 triangle where text overlap is high
    but accounting-specific keywords and amount ranges discriminate well.
    """

    raw_lower = df["itemName"].fillna("").astype(str).str.lower()

    # Intercompany allocation signal — strong indicator for 132098
    df["signal_allocation"] = raw_lower.str.contains(
        r"\ballocation\b|\bon\s+behalf\b",
        regex=True,
    ).astype(int)

    # Prepaid / implementation signal — indicator for 134001
    df["signal_prepaid"] = raw_lower.str.contains(
        r"\bprepay\b|\bprepaid\b|\bimplementation\b|\bannual\s+bill\b",
        regex=True,
    ).astype(int)

    # Entity / geography suffix signal — suggests intercompany routing (132098)
    # Matches: "- SG" at end, "CRS MY", "SPI", "Emerging Market"
    df["signal_entity_suffix"] = raw_lower.str.contains(
        r"[-\s](?:sg|my|hk|id|tw|ph|phl|vn)\s*$"
        r"|\bcrs\b"
        r"|\bspi\b"
        r"|\bemerging\s+market\b",
        regex=True,
    ).astype(int)

    # Amount bucket aligned to triangle class medians:
    #   0 = <$500 (typical 611202)
    #   1 = $500-$3000 (overlap / 132098 zone)
    #   2 = $3000-$10000 (132098 / 134001 overlap)
    #   3 = >$10000 (typical 134001)
    abs_amounts = df["itemTotalAmount"].astype(float).abs()
    df["amount_bucket"] = np.digitize(
        np.log1p(abs_amounts),
        bins=[np.log1p(500), np.log1p(3_000), np.log1p(10_000)],
    )

    return df


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add text and amount features used by every model branch."""

    df_out = df.copy()
    df_out[TEXT_FEATURE_COL] = df_out.apply(combine_text_fields, axis=1)
    df_out[TEXT_PATTERN_COL] = df_out[TEXT_FEATURE_COL].apply(build_text_pattern)
    amounts = df_out["itemTotalAmount"].astype(float)
    df_out["amount_log"] = np.sign(amounts) * np.log1p(np.abs(amounts))
    df_out["amount_abs_log"] = np.log1p(np.abs(amounts))
    df_out["is_negative"] = (amounts < 0).astype(int)
    df_out["is_zero"] = (amounts == 0).astype(int)
    df_out = _add_domain_signals(df_out)
    return df_out


class EmbeddingEncoder:
    """Load cached embeddings or compute them with SentenceTransformers."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return embeddings for the provided texts."""

        text_list = list(texts)
        expected_fingerprint = self._fingerprint(text_list)
        cached_embeddings = self._load_cache(expected_fingerprint, len(text_list))
        if cached_embeddings is not None:
            return cached_embeddings

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed and no valid embedding cache is available."
            ) from exc

        try:
            model = SentenceTransformer(self.config.model_name)
        except Exception as exc:
            raise RuntimeError(
                "Unable to load the embedding model. Provide a valid cache file or run with network "
                "access once so the model can be downloaded."
            ) from exc

        embeddings = model.encode(
            text_list,
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        self._save_cache(expected_fingerprint, embeddings)
        return embeddings

    def _load_cache(self, fingerprint: str, expected_rows: int) -> np.ndarray | None:
        cache_path = Path(self.config.cache_path)
        if not cache_path.exists():
            return None

        cached = joblib.load(cache_path)
        if isinstance(cached, dict) and {"fingerprint", "embeddings"} <= cached.keys():
            embeddings = np.asarray(cached["embeddings"])
            if cached["fingerprint"] == fingerprint and embeddings.shape[0] == expected_rows:
                return embeddings
            return None

        if isinstance(cached, np.ndarray) and cached.shape[0] == expected_rows:
            self._save_cache(fingerprint, cached)
            return cached

        return None

    def _save_cache(self, fingerprint: str, embeddings: np.ndarray) -> None:
        cache_path = Path(self.config.cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"fingerprint": fingerprint, "embeddings": np.asarray(embeddings)}, cache_path)

    @staticmethod
    def _fingerprint(texts: Sequence[str]) -> str:
        payload = json.dumps(list(texts), ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
