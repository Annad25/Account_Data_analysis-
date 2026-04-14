"""Model definitions for the hybrid expense classifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import HybridModelConfig, VendorPriorConfig
from .features import AMOUNT_FEATURE_COLUMNS, DOMAIN_FEATURE_COLUMNS, TEXT_FEATURE_COL, TEXT_PATTERN_COL


def _select_amount_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the engineered amount feature columns."""

    return frame[AMOUNT_FEATURE_COLUMNS]


class VendorStatsTransformer(BaseEstimator, TransformerMixin):
    """Encode train-only vendor support and ambiguity features."""

    feature_names_out_ = [
        "vendor_log_count",
        "vendor_unique_accounts",
        "vendor_top_share",
        "vendor_entropy",
    ]

    def __init__(self) -> None:
        self.vendor_to_stats_: dict[str, np.ndarray] = {}

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None) -> "VendorStatsTransformer":
        if y is None:
            raise ValueError("VendorStatsTransformer requires labels during fit.")

        vendor_series = self._extract_vendor_series(X)
        target_series = pd.Series(np.asarray(y), index=vendor_series.index)
        training_frame = pd.DataFrame({"vendorId": vendor_series, "target": target_series})

        self.vendor_to_stats_.clear()
        for vendor_id, subset in training_frame.groupby("vendorId"):
            counts = subset["target"].value_counts()
            total = float(counts.sum())
            probabilities = counts.to_numpy(dtype=float) / total
            entropy = float(-(probabilities * np.log(probabilities + 1e-12)).sum())
            top_share = float(probabilities.max())
            stats = np.array(
                [
                    np.log1p(total),
                    float(len(counts)),
                    top_share,
                    entropy,
                ],
                dtype=float,
            )
            self.vendor_to_stats_[vendor_id] = stats

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        vendor_series = self._extract_vendor_series(X)
        transformed = np.zeros((len(vendor_series), len(self.feature_names_out_)), dtype=float)
        for row_idx, vendor_id in enumerate(vendor_series):
            if vendor_id in self.vendor_to_stats_:
                transformed[row_idx] = self.vendor_to_stats_[vendor_id]
        return transformed

    @staticmethod
    def _extract_vendor_series(X: pd.DataFrame | np.ndarray) -> pd.Series:
        if isinstance(X, pd.DataFrame):
            if "vendorId" in X.columns:
                return X["vendorId"].reset_index(drop=True)
            return X.iloc[:, 0].reset_index(drop=True)

        values = np.asarray(X)
        if values.ndim == 2:
            values = values[:, 0]
        return pd.Series(values)


def _align_proba(
    proba: np.ndarray,
    model_classes: np.ndarray,
    full_classes: np.ndarray,
) -> np.ndarray:
    """Project a probability matrix onto a fixed global class order."""

    aligned = np.zeros((proba.shape[0], len(full_classes)), dtype=float)
    class_to_index = {label: idx for idx, label in enumerate(full_classes)}
    for model_idx, label in enumerate(model_classes):
        aligned[:, class_to_index[label]] = proba[:, model_idx]
    return aligned


def _build_split_labels(y: pd.Series, n_splits: int) -> np.ndarray:
    """Create stratification labels that tolerate extremely rare classes."""

    counts = y.value_counts()
    split_labels = y.astype(str).copy()
    rare_labels = counts[counts < n_splits].index
    split_labels.loc[split_labels.isin(rare_labels)] = "__rare_split_bucket__"
    return split_labels.to_numpy()


def _top_margin(proba: np.ndarray) -> np.ndarray:
    """Return the probability gap between the top two classes."""

    if proba.shape[1] < 2:
        return np.ones(proba.shape[0], dtype=float)
    top2 = np.partition(proba, -2, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


class VendorPrior:
    """Optional vendor prior built strictly from training data."""

    def __init__(self, config: VendorPriorConfig) -> None:
        self.config = config
        self.vendor_probabilities_: dict[str, np.ndarray] = {}
        self.classes_: np.ndarray | None = None

    def fit(self, vendor_ids: pd.Series, y: pd.Series, classes: np.ndarray) -> "VendorPrior":
        """Estimate vendor-level label distributions."""

        self.classes_ = np.asarray(classes)
        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        training_frame = pd.DataFrame({"vendorId": vendor_ids.to_numpy(), "target": y.to_numpy()})

        for vendor_id, subset in training_frame.groupby("vendorId"):
            counts = subset["target"].value_counts()
            total = int(counts.sum())
            top_count = int(counts.iloc[0])
            purity = top_count / total

            if total < self.config.min_records or purity < self.config.min_purity:
                continue

            probabilities = np.zeros(len(self.classes_), dtype=float)
            for label, count in counts.items():
                probabilities[class_to_index[label]] = count / total
            self.vendor_probabilities_[vendor_id] = probabilities

        return self

    def predict_proba(self, vendor_ids: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Return vendor priors and a mask showing which rows received one."""

        if self.classes_ is None:
            raise RuntimeError("VendorPrior must be fitted before prediction.")

        prior = np.zeros((len(vendor_ids), len(self.classes_)), dtype=float)
        matched = np.zeros(len(vendor_ids), dtype=bool)

        for row_idx, vendor_id in enumerate(vendor_ids):
            if vendor_id in self.vendor_probabilities_:
                prior[row_idx] = self.vendor_probabilities_[vendor_id]
                matched[row_idx] = True

        return prior, matched


class VendorTargetEncoder:
    """Smoothed vendor posterior encoder for stacking features."""

    def __init__(self, smoothing: float = 15.0) -> None:
        self.smoothing = smoothing
        self.classes_: np.ndarray | None = None
        self.global_prior_: np.ndarray | None = None
        self.vendor_posteriors_: dict[str, np.ndarray] = {}
        self.vendor_support_: dict[str, float] = {}

    def fit(self, vendor_ids: pd.Series, y: pd.Series, classes: np.ndarray) -> "VendorTargetEncoder":
        self.classes_ = np.asarray(classes)
        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        global_counts = y.value_counts()

        self.global_prior_ = np.zeros(len(self.classes_), dtype=float)
        for label, count in global_counts.items():
            self.global_prior_[class_to_index[label]] = count
        self.global_prior_ /= self.global_prior_.sum()

        training_frame = pd.DataFrame({"vendorId": vendor_ids.to_numpy(), "target": y.to_numpy()})
        self.vendor_posteriors_.clear()
        self.vendor_support_.clear()

        for vendor_id, subset in training_frame.groupby("vendorId"):
            counts = subset["target"].value_counts()
            total = float(counts.sum())
            posterior = self.global_prior_ * self.smoothing
            for label, count in counts.items():
                posterior[class_to_index[label]] += count
            posterior /= posterior.sum()
            self.vendor_posteriors_[vendor_id] = posterior
            self.vendor_support_[vendor_id] = total

        return self

    def transform(self, vendor_ids: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return smoothed posteriors, known-mask, and support features."""

        if self.classes_ is None or self.global_prior_ is None:
            raise RuntimeError("VendorTargetEncoder must be fitted before transform.")

        posteriors = np.tile(self.global_prior_, (len(vendor_ids), 1))
        known_mask = np.zeros(len(vendor_ids), dtype=bool)
        support = np.zeros((len(vendor_ids), 1), dtype=float)

        for row_idx, vendor_id in enumerate(vendor_ids):
            if vendor_id in self.vendor_posteriors_:
                posteriors[row_idx] = self.vendor_posteriors_[vendor_id]
                support[row_idx, 0] = np.log1p(self.vendor_support_[vendor_id])
                known_mask[row_idx] = True

        return posteriors, known_mask, support


class PrototypeReranker:
    """Embedding-prototype reranker for top-k candidate classes."""

    def __init__(self, temperature: float = 0.10) -> None:
        self.temperature = temperature
        self.classes_: np.ndarray | None = None
        self.prototype_matrix_: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray, y: pd.Series, classes: np.ndarray) -> "PrototypeReranker":
        self.classes_ = np.asarray(classes)
        normalized_embeddings = self._normalize(embeddings)

        prototypes = []
        y_series = pd.Series(y).reset_index(drop=True)
        for label in self.classes_:
            class_embeddings = normalized_embeddings[y_series == label]
            prototype = class_embeddings.mean(axis=0)
            prototypes.append(prototype)

        self.prototype_matrix_ = self._normalize(np.vstack(prototypes))
        return self

    def predict_proba(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return prototype probabilities and raw cosine similarities."""

        if self.prototype_matrix_ is None:
            raise RuntimeError("PrototypeReranker must be fitted before prediction.")

        normalized_embeddings = self._normalize(embeddings)
        similarity = normalized_embeddings @ self.prototype_matrix_.T
        logits = similarity / max(self.temperature, 1e-6)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        proba = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        return proba, similarity

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        norm = np.clip(norm, 1e-12, None)
        return matrix / norm


class ConfusionPairAdjuster:
    """Amount-based tiebreaker for high-confusion class pairs.

    When the model's top-2 predictions are both members of a known confusion
    set, this adjuster computes per-class Gaussian log-likelihood ratios from
    amount distributions learned on training data and nudges probabilities
    toward the amount-appropriate class.  Applied as a final post-blend step.
    """

    CONFUSION_CLASSES = frozenset(
        {
            "132098 IC Clearing account",
            "134001 Prepaid Operating Expense",
            "611202 Online Subscription/Tool",
        }
    )

    def __init__(self, strength: float = 0.20) -> None:
        self.strength = strength
        self._class_log_amount_stats: dict[str, tuple[float, float]] = {}
        self._confusion_indices: set[int] = set()
        self._classes: np.ndarray | None = None

    def fit(
        self,
        df_train: pd.DataFrame,
        y_train: pd.Series,
        classes: np.ndarray,
    ) -> "ConfusionPairAdjuster":
        """Learn per-class log-amount distributions from training data."""

        self._classes = np.asarray(classes)
        self._confusion_indices = {
            i for i, c in enumerate(self._classes) if c in self.CONFUSION_CLASSES
        }

        for cls in self.CONFUSION_CLASSES:
            mask = y_train == cls
            if mask.any():
                log_amounts = np.log1p(df_train.loc[mask, "itemTotalAmount"].astype(float).abs())
                self._class_log_amount_stats[cls] = (
                    float(log_amounts.mean()),
                    float(max(log_amounts.std(), 0.5)),
                )
        return self

    def adjust(self, proba: np.ndarray, df_input: pd.DataFrame) -> np.ndarray:
        """Adjust probabilities for records where top-2 are both confusion classes."""

        if (
            not self._confusion_indices
            or not self._class_log_amount_stats
            or self.strength <= 0
            or self._classes is None
        ):
            return proba

        adjusted = proba.copy()
        log_amounts = np.log1p(df_input["itemTotalAmount"].astype(float).abs().values)

        top2_idx = np.argpartition(adjusted, -2, axis=1)[:, -2:]
        confusion_idx_array = np.array(sorted(self._confusion_indices))

        needs_adjust = np.isin(top2_idx[:, 0], confusion_idx_array) & np.isin(
            top2_idx[:, 1], confusion_idx_array
        )

        if not needs_adjust.any():
            return proba

        for cls_idx in self._confusion_indices:
            cls_name = self._classes[cls_idx]
            if cls_name not in self._class_log_amount_stats:
                continue
            mean, std = self._class_log_amount_stats[cls_name]
            z = (log_amounts - mean) / std
            multiplier = np.exp(self.strength * (-0.5 * z * z))
            adjusted[needs_adjust, cls_idx] *= multiplier[needs_adjust]

        row_sums = adjusted[needs_adjust].sum(axis=1, keepdims=True)
        adjusted[needs_adjust] /= np.clip(row_sums, 1e-12, None)

        return adjusted


class TextBranchModel:
    """Sparse text+amount branch built on TF-IDF and multinomial logistic regression."""

    def __init__(self, config: HybridModelConfig) -> None:
        self.config = config
        self.pipeline = Pipeline(
            steps=[
                (
                    "features",
                    ColumnTransformer(
                        transformers=[
                            (
                                "word_tfidf",
                                TfidfVectorizer(
                                    analyzer="word",
                                    ngram_range=(1, 2),
                                    min_df=2,
                                    max_features=config.word_max_features,
                                    sublinear_tf=True,
                                ),
                                TEXT_FEATURE_COL,
                            ),
                            (
                                "char_tfidf",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    min_df=2,
                                    max_features=config.char_max_features,
                                    sublinear_tf=True,
                                ),
                                TEXT_FEATURE_COL,
                            ),
                            (
                                "pattern_tfidf",
                                TfidfVectorizer(
                                    analyzer="word",
                                    ngram_range=(1, 2),
                                    min_df=2,
                                    max_features=config.pattern_max_features,
                                    sublinear_tf=True,
                                ),
                                TEXT_PATTERN_COL,
                            ),
                            (
                                "amount_features",
                                Pipeline(
                                    steps=[
                                        (
                                            "select_amount",
                                            FunctionTransformer(
                                                _select_amount_columns,
                                                validate=False,
                                            ),
                                        ),
                                        ("scale_amount", StandardScaler()),
                                    ]
                                ),
                                AMOUNT_FEATURE_COLUMNS,
                            ),
                            (
                                "vendor_onehot",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    min_frequency=config.vendor_onehot_min_frequency,
                                    sparse_output=True,
                                ),
                                ["vendorId"],
                            ),
                            (
                                "vendor_stats",
                                Pipeline(
                                    steps=[
                                        ("vendor_stats", VendorStatsTransformer()),
                                        ("scale_vendor_stats", StandardScaler()),
                                    ]
                                ),
                                ["vendorId"],
                            ),
                            (
                                "domain_signals",
                                StandardScaler(),
                                DOMAIN_FEATURE_COLUMNS,
                            ),
                        ],
                        sparse_threshold=0.3,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=config.text_c,
                        max_iter=config.max_iter,
                        class_weight="balanced",
                        solver="saga",
                        multi_class="multinomial",
                        n_jobs=1,
                        random_state=config.random_state,
                    ),
                ),
            ]
        )

    _INPUT_COLS = [TEXT_FEATURE_COL, TEXT_PATTERN_COL, "vendorId"] + AMOUNT_FEATURE_COLUMNS + DOMAIN_FEATURE_COLUMNS

    def fit(self, df_train: pd.DataFrame, y: pd.Series) -> "TextBranchModel":
        self.pipeline.fit(df_train[self._INPUT_COLS], y)
        return self

    def predict_proba(self, df_input: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df_input[self._INPUT_COLS])

    @property
    def classes_(self) -> np.ndarray:
        return self.pipeline.named_steps["classifier"].classes_


class EmbeddingBranchModel:
    """Dense embedding+amount+domain branch built on multinomial logistic regression."""

    def __init__(self, config: HybridModelConfig) -> None:
        self.config = config
        self.amount_scaler = StandardScaler()
        self.domain_scaler = StandardScaler()
        self.classifier = LogisticRegression(
            C=config.embedding_c,
            max_iter=config.max_iter,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=1,
            random_state=config.random_state,
        )

    def _build_features(
        self,
        embeddings: np.ndarray,
        df: pd.DataFrame,
        *,
        fit: bool = False,
    ) -> np.ndarray:
        if fit:
            amount_matrix = self.amount_scaler.fit_transform(df[AMOUNT_FEATURE_COLUMNS])
            domain_matrix = self.domain_scaler.fit_transform(df[DOMAIN_FEATURE_COLUMNS])
        else:
            amount_matrix = self.amount_scaler.transform(df[AMOUNT_FEATURE_COLUMNS])
            domain_matrix = self.domain_scaler.transform(df[DOMAIN_FEATURE_COLUMNS])
        return np.hstack([embeddings, amount_matrix, domain_matrix])

    def fit(self, embeddings: np.ndarray, df_train: pd.DataFrame, y: pd.Series) -> "EmbeddingBranchModel":
        features = self._build_features(embeddings, df_train, fit=True)
        self.classifier.fit(features, y)
        return self

    def predict_proba(self, embeddings: np.ndarray, df_input: pd.DataFrame) -> np.ndarray:
        features = self._build_features(embeddings, df_input)
        return self.classifier.predict_proba(features)

    @property
    def classes_(self) -> np.ndarray:
        return self.classifier.classes_


@dataclass
class PredictionFrame:
    """Structured prediction output for downstream analysis."""

    frame: pd.DataFrame


class HybridExpenseClassifier:
    """Hybrid classifier that combines text, embeddings, and an optional vendor prior."""

    def __init__(self, config: HybridModelConfig) -> None:
        self.config = config
        self.text_model = TextBranchModel(config)
        self.embedding_model = EmbeddingBranchModel(config)
        self.vendor_prior = VendorPrior(config.vendor_prior)
        self.vendor_target_encoder = VendorTargetEncoder(config.vendor_target_smoothing)
        self.prototype_reranker = PrototypeReranker(config.prototype_temperature)
        self.confusion_adjuster = ConfusionPairAdjuster(config.confusion_adjust_strength)
        self.stacker: LogisticRegression | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, df_train: pd.DataFrame, embeddings_train: np.ndarray, target_col: str) -> "HybridExpenseClassifier":
        y_train = df_train[target_col].copy()
        self.text_model.fit(df_train, y_train)
        self.embedding_model.fit(embeddings_train, df_train, y_train)

        if not np.array_equal(self.text_model.classes_, self.embedding_model.classes_):
            raise RuntimeError("Branch class orders do not match.")

        self.classes_ = self.text_model.classes_
        if self.config.vendor_prior.enabled:
            self.vendor_prior.fit(df_train["vendorId"], y_train, self.classes_)
        self.vendor_target_encoder.fit(df_train["vendorId"], y_train, self.classes_)
        self.prototype_reranker.fit(embeddings_train, y_train, self.classes_)
        self.confusion_adjuster.fit(df_train, y_train, self.classes_)
        if self.config.enable_stacking:
            self._fit_stacker(df_train, embeddings_train, y_train)
        return self

    def predict_proba(self, df_input: pd.DataFrame, embeddings_input: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return final probabilities and a vendor-prior mask."""

        if self.classes_ is None:
            raise RuntimeError("HybridExpenseClassifier must be fitted before prediction.")

        base_bundle = self._build_base_bundle(
            df_input,
            embeddings_input,
            self.text_model,
            self.embedding_model,
            self.vendor_prior,
            self.vendor_target_encoder,
            self.prototype_reranker,
            self.classes_,
        )

        if self.stacker is None:
            final_proba = self.confusion_adjuster.adjust(
                base_bundle["final_proba"], df_input
            )
            return final_proba, base_bundle["vendor_prior_mask"]

        meta_features = self._assemble_meta_features(base_bundle)
        stacked_proba = self.stacker.predict_proba(meta_features)
        stacked_proba = _align_proba(stacked_proba, self.stacker.classes_, self.classes_)
        return stacked_proba, base_bundle["vendor_prior_mask"]

    def predict(self, df_input: pd.DataFrame, embeddings_input: np.ndarray) -> PredictionFrame:
        """Return predictions, confidence, and review flags."""

        probabilities, vendor_mask = self.predict_proba(df_input, embeddings_input)
        pred_idx = probabilities.argmax(axis=1)
        predictions = self.classes_[pred_idx]
        confidence = probabilities.max(axis=1)

        frame = pd.DataFrame(
            {
                "prediction": predictions,
                "confidence": confidence,
                "vendor_prior_applied": vendor_mask,
                "needs_review": confidence < self.config.review_threshold,
            },
            index=df_input.index,
        )
        return PredictionFrame(frame=frame)

    def _fit_stacker(self, df_train: pd.DataFrame, embeddings_train: np.ndarray, y_train: pd.Series) -> None:
        """Train a meta-model on out-of-fold base predictions."""

        n_splits, split_labels = self._resolve_stacking_setup(y_train)
        if n_splits < 2:
            self.stacker = None
            return

        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.config.random_state,
        )

        oof_features: np.ndarray | None = None
        for fold_train_idx, fold_val_idx in splitter.split(np.zeros(len(y_train)), split_labels):
            fold_train_df = df_train.iloc[fold_train_idx].copy()
            fold_val_df = df_train.iloc[fold_val_idx].copy()
            fold_embeddings_train = embeddings_train[fold_train_idx]
            fold_embeddings_val = embeddings_train[fold_val_idx]
            fold_y_train = y_train.iloc[fold_train_idx].copy()

            fold_text_model = TextBranchModel(self.config)
            fold_embedding_model = EmbeddingBranchModel(self.config)
            fold_vendor_prior = VendorPrior(self.config.vendor_prior)
            fold_vendor_target = VendorTargetEncoder(self.config.vendor_target_smoothing)
            fold_prototype = PrototypeReranker(self.config.prototype_temperature)

            fold_text_model.fit(fold_train_df, fold_y_train)
            fold_embedding_model.fit(fold_embeddings_train, fold_train_df, fold_y_train)
            if self.config.vendor_prior.enabled:
                fold_vendor_prior.fit(fold_train_df["vendorId"], fold_y_train, self.classes_)
            fold_vendor_target.fit(fold_train_df["vendorId"], fold_y_train, self.classes_)
            fold_prototype.fit(fold_embeddings_train, fold_y_train, self.classes_)

            fold_bundle = self._build_base_bundle(
                fold_val_df,
                fold_embeddings_val,
                fold_text_model,
                fold_embedding_model,
                fold_vendor_prior,
                fold_vendor_target,
                fold_prototype,
                self.classes_,
            )
            fold_meta = self._assemble_meta_features(fold_bundle)

            if oof_features is None:
                oof_features = np.zeros((len(df_train), fold_meta.shape[1]), dtype=float)
            oof_features[fold_val_idx] = fold_meta

        if oof_features is None:
            self.stacker = None
            return

        self.stacker = LogisticRegression(
            C=self.config.stacker_c,
            max_iter=self.config.max_iter,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            n_jobs=1,
            random_state=self.config.random_state,
        )
        self.stacker.fit(oof_features, y_train)

    def _resolve_stacking_setup(self, y_train: pd.Series) -> tuple[int, np.ndarray]:
        """Choose a feasible number of CV folds for OOF stacking."""

        max_candidate = min(self.config.stacking_cv_splits, len(y_train))
        for n_splits in range(max_candidate, 1, -1):
            split_labels = _build_split_labels(y_train, n_splits)
            if pd.Series(split_labels).value_counts().min() >= n_splits:
                return n_splits, split_labels
        return 0, np.asarray([])

    def _build_base_bundle(
        self,
        df_input: pd.DataFrame,
        embeddings_input: np.ndarray,
        text_model: TextBranchModel,
        embedding_model: EmbeddingBranchModel,
        vendor_prior: VendorPrior,
        vendor_target_encoder: VendorTargetEncoder,
        prototype_reranker: PrototypeReranker,
        full_classes: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Build aligned base-model outputs for stacking or direct blending."""

        text_proba = _align_proba(text_model.predict_proba(df_input), text_model.classes_, full_classes)
        embedding_proba = _align_proba(
            embedding_model.predict_proba(embeddings_input, df_input),
            embedding_model.classes_,
            full_classes,
        )

        blend_proba = self.config.text_weight * text_proba + self.config.embedding_weight * embedding_proba
        weight_totals = np.full(len(df_input), self.config.text_weight + self.config.embedding_weight, dtype=float)

        vendor_prior_proba = np.zeros_like(blend_proba)
        vendor_prior_mask = np.zeros(len(df_input), dtype=bool)
        if self.config.vendor_prior.enabled:
            vendor_prior_proba, vendor_prior_mask = vendor_prior.predict_proba(df_input["vendorId"])
            blend_proba += self.config.vendor_prior.weight * vendor_prior_proba
            weight_totals += self.config.vendor_prior.weight * vendor_prior_mask.astype(float)

        vendor_target_proba, vendor_target_known, vendor_target_support = vendor_target_encoder.transform(
            df_input["vendorId"]
        )
        blend_proba += (
            self.config.vendor_target_weight
            * vendor_target_proba
            * vendor_target_known.astype(float)[:, None]
        )
        weight_totals += self.config.vendor_target_weight * vendor_target_known.astype(float)
        blend_proba /= weight_totals[:, None]

        prototype_proba, prototype_similarity = prototype_reranker.predict_proba(embeddings_input)
        rerank_scores = self._apply_topk_rerank(blend_proba, prototype_similarity)
        rerank_scores = rerank_scores - rerank_scores.max(axis=1, keepdims=True)
        rerank_exp = np.exp(rerank_scores)
        final_proba = rerank_exp / rerank_exp.sum(axis=1, keepdims=True)

        return {
            "text_proba": text_proba,
            "embedding_proba": embedding_proba,
            "blend_proba": blend_proba,
            "final_proba": final_proba,
            "prototype_proba": prototype_proba,
            "prototype_similarity": prototype_similarity,
            "vendor_prior_proba": vendor_prior_proba,
            "vendor_prior_mask": vendor_prior_mask,
            "vendor_target_proba": vendor_target_proba,
            "vendor_target_known": vendor_target_known,
            "vendor_target_support": vendor_target_support,
        }

    @staticmethod
    def _assemble_meta_features(base_bundle: dict[str, np.ndarray]) -> np.ndarray:
        """Construct meta-model features from base outputs."""

        text_proba = base_bundle["text_proba"]
        embedding_proba = base_bundle["embedding_proba"]
        blend_proba = base_bundle["blend_proba"]
        vendor_prior_proba = base_bundle["vendor_prior_proba"]
        vendor_target_proba = base_bundle["vendor_target_proba"]
        vendor_prior_mask = base_bundle["vendor_prior_mask"].astype(float).reshape(-1, 1)
        vendor_target_known = base_bundle["vendor_target_known"].astype(float).reshape(-1, 1)
        vendor_target_support = base_bundle["vendor_target_support"]

        text_pred = text_proba.argmax(axis=1)
        emb_pred = embedding_proba.argmax(axis=1)
        blend_pred = blend_proba.argmax(axis=1)

        scalar_features = np.hstack(
            [
                text_proba.max(axis=1, keepdims=True),
                embedding_proba.max(axis=1, keepdims=True),
                blend_proba.max(axis=1, keepdims=True),
                _top_margin(text_proba).reshape(-1, 1),
                _top_margin(embedding_proba).reshape(-1, 1),
                _top_margin(blend_proba).reshape(-1, 1),
                (text_pred == emb_pred).astype(float).reshape(-1, 1),
                (text_pred == blend_pred).astype(float).reshape(-1, 1),
                (emb_pred == blend_pred).astype(float).reshape(-1, 1),
                vendor_prior_mask,
                vendor_target_known,
                vendor_target_support,
            ]
        )

        return np.hstack(
            [
                blend_proba,
                text_proba,
                embedding_proba,
                vendor_prior_proba,
                vendor_target_proba,
                scalar_features,
            ]
        )

    def _apply_topk_rerank(self, blend_proba: np.ndarray, prototype_similarity: np.ndarray) -> np.ndarray:
        """Rerank only the most plausible classes using prototype similarity."""

        num_classes = blend_proba.shape[1]
        top_k = max(1, min(self.config.rerank_top_k, num_classes))
        base_scores = np.log(np.clip(blend_proba, 1e-12, None))

        candidate_mask = np.zeros_like(blend_proba, dtype=bool)
        base_top_idx = np.argpartition(blend_proba, -top_k, axis=1)[:, -top_k:]
        proto_top_idx = np.argpartition(prototype_similarity, -top_k, axis=1)[:, -top_k:]
        row_idx = np.arange(len(blend_proba))[:, None]
        candidate_mask[row_idx, base_top_idx] = True
        candidate_mask[row_idx, proto_top_idx] = True

        rerank_scores = base_scores.copy()
        rerank_scores[candidate_mask] += (
            self.config.prototype_weight * prototype_similarity[candidate_mask] / max(self.config.prototype_temperature, 1e-6)
        )
        rerank_scores[~candidate_mask] -= 4.0
        return rerank_scores
