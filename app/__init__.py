import os
import secrets

from flask import Flask


def create_app():
    app = Flask(__name__)

    # Set SECRET_KEY in the environment for any persistent or deployed
    # environment. A random per-process key is used only as a safe local
    # development fallback; sessions will reset when the app restarts.
    secret_key = os.environ.get("SECRET_KEY")
    if not secret_key:
        secret_key = secrets.token_hex(32)
        app.logger.warning(
            "SECRET_KEY is not set; using a temporary development key. "
            "Set SECRET_KEY in the environment before deployment."
        )

    app.config["SECRET_KEY"] = secret_key

    from app.routes import main
    app.register_blueprint(main)

    return app
