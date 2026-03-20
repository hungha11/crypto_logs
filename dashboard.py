import streamlit as st
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

# MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Bitcoin Behavioral Intelligence",
    page_icon="₿",
    layout="wide",
)

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

# Navigation setup
from app.views.story import render as render_story
from app.views.deep_dive import render as render_dive
from app.views.entity_lookup import render as render_lookup

PAGES = {
    "1. The Story": render_story,
    "2. Deep Dive": render_dive,
    "3. Entity Lookup": render_lookup
}

# Sidebar UI
st.sidebar.title("₿ Intelligence PoC")
st.sidebar.markdown("---")

selection = st.sidebar.radio(
    "Navigation", 
    list(PAGES.keys()),
    key='nav_radio_v3'
)

st.sidebar.markdown("---")
st.sidebar.info("PoC for Bitcoin Behavioral Segmentation and Macro Response Mapping.")

# Render selected page
PAGES[selection]()
