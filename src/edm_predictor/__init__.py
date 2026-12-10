"""Flask application for the Wub and Bass lineup predictor."""

from flask import Flask, render_template

from src.edm_predictor.prediction_service import PredictionService


prediction_service = PredictionService()


def create_app():
    """Create and configure the Flask application."""
    app = Flask(__name__)

    @app.route("/")
    def home():
        """Display the application home page."""
        festivals = ["Lost Lands", "Bass Canyon"]
        return render_template("index.html", festivals=festivals)

    @app.route("/predictions/<festival>")
    def festival_predictions(festival):
        """Display the model's predictions for one festival."""
        festival_names = {
            "lost-lands": "Lost Lands",
            "bass-canyon": "Bass Canyon",
        }
        festival_name = festival_names.get(festival.lower())

        if festival_name is None:
            return render_template(
                "error.html",
                message="That festival is not available.",
            ), 404

        try:
            predictions = prediction_service.get_predictions(
                festival=festival_name,
                top_n=20,
            )[festival_name]
        except FileNotFoundError as error:
            return render_template("error.html", message=str(error)), 500

        return render_template(
            "predictions.html",
            festival=festival_name,
            predictions=predictions,
        )

    return app


app = create_app()
