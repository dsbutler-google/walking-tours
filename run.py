"""CLI entrypoint for launching the Scenic Walking Tours Flask server."""

from __future__ import annotations

from walking_tours.app import create_app
from walking_tours.config import AppConfig


def main() -> None:
    """Load environment configuration and start the Flask server."""
    config = AppConfig.from_env()
    app = create_app(config)
    app.run(host="127.0.0.1", port=config.port, debug=config.flask_debug, threaded=True)


if __name__ == "__main__":
    main()
