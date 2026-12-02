"""Reusable UI pieces: money formatting, insight cards, route pickers, data notice."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from .. import config
from . import theme


def money(v) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{config.CURRENCY_SYMBOL}{v:,.0f}"


def snapshot_notice() -> None:
    st.caption(":material/flight: Historical data: fares for flights departing 11 Feb - 31 Mar 2022 on six "
               "Indian domestic airlines, collected as a single snapshot. Not live prices and not a booking quote.")


def insight_card(title: str, text: str, kind: str = "info") -> None:
    color, _icon, bg = theme.KIND_STYLE.get(kind, theme.KIND_STYLE["info"])
    st.html(f'<div class="fc-card" style="border-left:5px solid {color}; background:{bg};">'
            f'<div class="t">{html.escape(title)}</div><div class="b">{html.escape(text)}</div></div>')


def route_picker(df: pd.DataFrame, key: str, default_src: str = "Delhi", default_dst: str = "Mumbai",
                 cols=None) -> tuple[str, str]:
    cities = sorted(df["source_city"].unique())
    c1, c2 = cols if cols else st.columns(2)
    src = c1.selectbox("From", cities, index=cities.index(default_src) if default_src in cities else 0,
                       key=f"{key}_src")
    dests = [c for c in sorted(df["destination_city"].unique()) if c != src]
    dst_default = default_dst if default_dst in dests else dests[0]
    dst = c2.selectbox("To", dests, index=dests.index(dst_default), key=f"{key}_dst")
    return src, dst


def class_picker(key: str, container=st) -> str:
    return container.segmented_control("Class", config.CLASS_ORDER, default="Economy", key=f"{key}_cls") or "Economy"


def any_option(label: str, options, key: str, container=st):
    """Selectbox with an 'Any' option. Returns None for Any."""
    choice = container.selectbox(label, ["Any"] + list(options), key=key)
    return None if choice == "Any" else choice
