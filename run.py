"""Development entry point for the Flask application."""

from src.edm_predictor import app


if __name__ == "__main__":
    app.run(debug=True)
