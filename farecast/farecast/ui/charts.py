"""Plotly chart helpers with consistent sky-theme styling."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .. import config
from . import theme

MONEY = config.CURRENCY_SYMBOL


def style(fig: go.Figure, height: int = 380, money_axis: str | None = "y") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Arial, sans-serif", color=theme.TEXT, size=13),
        title_font=dict(color=theme.SKY_DEEP, size=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        colorway=theme.SERIES, hoverlabel=dict(bgcolor="#FFFFFF"),
    )
    fig.update_xaxes(gridcolor="#E6F1FB", zeroline=False, linecolor="#CFE6F8")
    fig.update_yaxes(gridcolor="#E6F1FB", zeroline=False, linecolor="#CFE6F8")
    if money_axis == "y":
        fig.update_yaxes(tickprefix=MONEY, tickformat=",.0f")
    elif money_axis == "x":
        fig.update_xaxes(tickprefix=MONEY, tickformat=",.0f")
    return fig


def median_bar(df: pd.DataFrame, x: str, title: str, color: str | None = None, order=None,
               horizontal: bool = False, height: int = 360) -> go.Figure:
    kw = dict(category_orders={x: order} if order else None)
    if horizontal:
        fig = px.bar(df, y=x, x="median", color=color, orientation="h", title=title,
                     color_discrete_map=theme.CLASS_COLORS, text_auto=",.0f", **kw)
        fig.update_traces(marker_color=None if color else theme.SKY)
        return style(fig, height, money_axis="x")
    fig = px.bar(df, x=x, y="median", color=color, title=title, barmode="group",
                 color_discrete_map=theme.CLASS_COLORS, text_auto=",.0f", **kw)
    if not color:
        fig.update_traces(marker_color=theme.SKY)
    return style(fig, height)


def box_by(df: pd.DataFrame, x: str, title: str, order=None, height: int = 380, log: bool = False) -> go.Figure:
    fig = px.box(df, x=x, y="price", title=title, points=False,
                 category_orders={x: order} if order else None, color_discrete_sequence=[theme.SKY])
    fig.update_traces(marker_color=theme.SKY, line_color=theme.SKY_DEEP, fillcolor="rgba(93,183,245,.35)")
    if log:
        fig.update_yaxes(type="log")
    return style(fig, height)


def band_curve(x, median, low, high, title: str, name="Observed median", band_name="Middle 50%",
               color=theme.SKY, height: int = 400) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(high) + list(low)[::-1], fill="toself",
                             fillcolor="rgba(93,183,245,.25)", line=dict(width=0), name=band_name,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=median, mode="lines+markers", name=name,
                             line=dict(color=color, width=3), marker=dict(size=5)))
    fig.update_layout(title=title)
    return style(fig, height)
