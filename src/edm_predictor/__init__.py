from flask import Flask, render_template


def create_app():
    app = Flask(__name__)

    @app.route("/")
    def home():
        """Display the application home page."""
        festivals = ["Lost Lands", "Bass Canyon"]
        return render_template("index.html", festivals=festivals)

    return app


app = create_app()