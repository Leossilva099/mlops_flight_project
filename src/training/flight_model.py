"""MLflow pyfunc wrapper: raw BTS columns in, one label string per flight out.

Self-contained on purpose (numpy/pandas only, no pyarrow/eda imports): it is
loaded by the serving image, which does not ship the preprocessing code.
Logged with code_paths=[this file] so MLflow can unpickle it there.
"""
import mlflow.pyfunc
import numpy as np
import pandas as pd

CLASS_NAMES = ["on_time", "moderate_delay", "severe_delay"]
CATEGORICAL_COLS = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
MODEL_FEATURES = ["MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "ORIGIN", "DEST",
                  "CRS_DEP_TIME_MINUTES", "CRS_ARR_TIME_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]


def hhmm_to_minutes(values):
    """Same rule as preprocessing.data_preprocessing.hhmm_to_minutes (a test keeps them equal)."""
    values = pd.to_numeric(values, errors="coerce")
    values = values.mask(values.eq(2400), 0)
    hours, minutes = values.floordiv(100), values.mod(100)
    valid = hours.between(0, 23) & minutes.between(0, 59)
    return (hours * 60 + minutes).where(valid).astype("float32")


def to_model_frame(raw, categories):
    """Raw BTS frame -> the exact feature frame the model was trained on.

    Missing columns / bad values become NaN; unseen categories become NaN.
    """
    def col(name):
        return raw[name] if name in raw else pd.Series(np.nan, index=raw.index)

    out = pd.DataFrame(index=raw.index)
    for c in ("MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "CRS_ELAPSED_TIME", "DISTANCE"):
        out[c] = pd.to_numeric(col(c), errors="coerce")
    out["CRS_DEP_TIME_MINUTES"] = hhmm_to_minutes(col("CRS_DEP_TIME"))
    out["CRS_ARR_TIME_MINUTES"] = hhmm_to_minutes(col("CRS_ARR_TIME"))
    for c in CATEGORICAL_COLS:
        out[c] = pd.Categorical(col(c).astype("object"), categories=categories[c])
    return out[MODEL_FEATURES]


class FlightDelayModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, categories):
        self.model = model  # fitted LGBMClassifier; class ids follow CLASS_NAMES
        self.categories = categories  # {categorical col: categories seen in training}

    def predict(self, context, model_input, params=None):
        frame = to_model_frame(pd.DataFrame(model_input), self.categories)
        ids = np.argmax(self.model.predict_proba(frame), axis=1)
        return [CLASS_NAMES[i] for i in ids]
