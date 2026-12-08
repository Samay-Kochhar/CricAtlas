"""Vercel entry point for the existing Streamlit application."""

from pathlib import Path

from streamlit import App

app = App(Path(__file__).with_name("streamlit_app.py"))
