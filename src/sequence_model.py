"""Optional LSTM sequence model (PyTorch) -- Module 4b.

Torch is NOT a required dependency (it lives in
requirements-optional.txt). Import of this module must never fail:
torch is imported lazily inside the class, and using it without torch
installed raises a clear ImportError.
"""

from __future__ import annotations


class LSTMRiskModel:
    """Sequence model over the per-event CDM history (optional).

    Same interface as HybridRiskModel: fit(X, y) / predict(X).

    Raises ImportError on construction if PyTorch is not installed.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "LSTMRiskModel requires torch. Install it with "
                "`pip install -r requirements-optional.txt`."
            ) from exc
        raise NotImplementedError(
            "LSTMRiskModel is an optional extra (BUILD_PROMPT Step 6 "
            "covers only HybridRiskModel and LightGBMRiskModel)."
        )
