from datetime import datetime
from urllib.parse import quote
import feedparser
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import streamlit.components.v1 as components
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

st.set_page_config(
    page_title="XAU AI // Futuristic Terminal",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# --- Futuristic Cyberpunk / Glassmorphism CSS + PWA Meta Tags ---
st.markdown(
    """
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <meta name="apple-mobile-web-app-title" content="XAU Terminal">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="theme-color" content="#050811">
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        .stApp {
            background: radial-gradient(circle at 20% 0%, #0d1f3a 0%, #060913 48%, #04060c 100%);
            color: #e2e8f0;
            font-family: 'JetBrains Mono', monospace;
        }
        .block-container {
            padding-top: 1rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, .hud-title {
            font-family: 'Orbitron', sans-serif !important;
            letter-spacing: 0.06em;
        }
        .stButton > button {
            width: 100%;
            min-height: 44px;
            font-family: 'Orbitron', sans-serif;
            font-size: 0.8rem;
            letter-spacing: 0.08em;
            color: #00f5ff;
            background: rgba(0, 245, 255, 0.08);
            border: 1px solid rgba(0, 245, 255, 0.45);
            border-radius: 12px;
            box-shadow: 0 0 14px rgba(0, 245, 255, 0.18);
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: rgba(0, 245, 255, 0.2);
            box-shadow: 0 0 22px rgba(0, 245, 255, 0.4);
        }
        .live-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            color: #00ffaa;
            background: rgba(0, 255, 170, 0.1);
            border: 1px solid rgba(0, 255, 170, 0.4);
            padding: 3px 10px;
            border-radius: 999px;
            letter-spacing: 0.1em;
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #00ffaa;
            box-shadow: 0 0 10px #00ffaa;
            animation: pulse 1.2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.85); opacity: 0.6; }
            50% { transform: scale(1.25); opacity: 1; }
            100% { transform: scale(0.85); opacity: 0.6; }
