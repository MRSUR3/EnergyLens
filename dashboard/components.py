
from html import escape

import streamlit as st

from dashboard.theme import (
    APP_NAME,
    APP_VERSION,
    APP_TAGLINE
)


def render_brand():

    st.html(
        f"""
        <div class="el-brand">
            <div class="el-brand-icon">
                ⚡
            </div>
            <div>
                <div class="el-brand-name">
                    {escape(APP_NAME)}
                </div>
                <div class="el-brand-tagline">
                    {escape(APP_TAGLINE)}
                </div>
            </div>
        </div>
        """
    )


def render_page_header(
    title,
    description,
    eyebrow="Energy Intelligence"
):

    st.html(
        f"""
        <div class="el-page-header">
            <div class="el-eyebrow">
                {escape(eyebrow)}
            </div>
            <div class="el-page-title"
                 role="heading"
                 aria-level="1">
                {escape(title)}
            </div>
            <div class="el-page-description">
                {escape(description)}
            </div>
        </div>
        """
    )


def render_footer():

    st.html(
        f"""
        <div class="el-footer">
            <strong>
                {escape(APP_NAME)}
                v{escape(APP_VERSION)}
            </strong>
            <br>
            A machine learning portfolio project.
            <br>
            Forecasts are estimates and should
            not be used for safety-critical
            decisions.
        </div>
        """
    )
