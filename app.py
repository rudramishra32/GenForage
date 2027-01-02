"""Vercel Flask entry point. No training or untrusted model deserialization."""
from genforage_v2.app import create_app
app=create_app()
