"""WSGI entry point for production application servers."""

from app import create_app

app = create_app()
