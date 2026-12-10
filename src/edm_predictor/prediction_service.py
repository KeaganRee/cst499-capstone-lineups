#TODO: comment and analyze

from pathlib import Path

from src.edm_predictor.models.mlp_model import load_model, predict_lineups


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mlp_lineup_model.pt"
DEFAULT_PREDICTION_YEAR = 2026
DEFAULT_TOP_N = 20


class PredictionService:
    """Load the trained model and provide festival lineup predictions."""

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        data_path=DEFAULT_DATA_PATH,
        prediction_year=DEFAULT_PREDICTION_YEAR,
    ):
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)
        self.prediction_year = prediction_year
        self.model = None
        self.preprocessing = None

    def load(self):
        """Load the saved model once and return the service."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Saved model not found at {self.model_path}. "
                "Train the MLP before requesting predictions."
            )

        self.model, self.preprocessing = load_model(self.model_path)
        return self

    def _ensure_loaded(self):
        if self.model is None or self.preprocessing is None:
            self.load()

    def get_predictions(self, festival=None, top_n=DEFAULT_TOP_N):
        """Return predictions for one festival or all festivals.

        The returned value is made up of ordinary dictionaries so it can be
        passed directly to a Flask template or converted to JSON.
        """
        self._ensure_loaded()

        predictions = predict_lineups(
            self.model,
            self.preprocessing,
            data_path=self.data_path,
            prediction_year=self.prediction_year,
            top_n=top_n,
        )

        if festival is not None:
            if festival not in predictions:
                available = ", ".join(sorted(predictions))
                raise ValueError(
                    f"Unknown festival '{festival}'. Available festivals: {available}."
                )
            predictions = {festival: predictions[festival]}

        return {
            festival_name: dataframe[
                ["artist", "predicted_probability", "prediction_score"]
            ].to_dict(orient="records")
            for festival_name, dataframe in predictions.items()
        }


def get_predictions(
    festival=None,
    top_n=DEFAULT_TOP_N,
    model_path=DEFAULT_MODEL_PATH,
    data_path=DEFAULT_DATA_PATH,
    prediction_year=DEFAULT_PREDICTION_YEAR,
):
    """Convenience function for one-time prediction requests."""
    service = PredictionService(
        model_path=model_path,
        data_path=data_path,
        prediction_year=prediction_year,
    )
    return service.get_predictions(festival=festival, top_n=top_n)
