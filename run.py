""" Run this file to start up the app using the predictions from the pre-trained model"""

from src.edm_predictor import app


if __name__ == "__main__":
    app.run(debug=True)
