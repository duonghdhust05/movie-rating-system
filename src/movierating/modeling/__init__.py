"""TV3 EDA, Tabular/Text Preprocessing, Baselines, TabM Training & Inference."""

from movierating.modeling.baselines import ConstantMedianBaseline, GenreMeanBaseline
from movierating.modeling.eda import generate_eda_reports
from movierating.modeling.embeddings import (
    TextEmbeddingScaler,
    compute_text_input_hash,
    encode_movie_texts,
    fuse_tabular_and_text,
)
from movierating.modeling.inference import IMDbRatingPredictor, export_handover_package
from movierating.modeling.preprocessing import (
    DROP_REASONS,
    FINAL_FEATURE_COLS,
    MISSING_INDICATORS,
    SELECTED_FEATURE_COLS,
    TabularPreprocessor,
)
from movierating.modeling.train import (
    DEFAULT_TABM_MODEL_CONFIG,
    DEFAULT_TABM_TRAIN_CONFIG,
    predict_tabm,
    run_experiments,
    split_by_year,
    train_tabm,
)

__all__ = [
    "ConstantMedianBaseline",
    "DEFAULT_TABM_MODEL_CONFIG",
    "DEFAULT_TABM_TRAIN_CONFIG",
    "DROP_REASONS",
    "FINAL_FEATURE_COLS",
    "GenreMeanBaseline",
    "IMDbRatingPredictor",
    "MISSING_INDICATORS",
    "SELECTED_FEATURE_COLS",
    "TabularPreprocessor",
    "TextEmbeddingScaler",
    "compute_text_input_hash",
    "encode_movie_texts",
    "export_handover_package",
    "fuse_tabular_and_text",
    "generate_eda_reports",
    "predict_tabm",
    "run_experiments",
    "split_by_year",
    "train_tabm",
]
