"""'Sky' theme: sky-blue palette with flight imagery (plane, clouds, dashed flight path).

Works together with .streamlit/config.toml, which sets the base Streamlit colours.
"""
import base64

SKY_DEEP = "#0A4D8C"     # headings, dark text accents
SKY = "#1E8FE1"          # primary sky blue
SKY_MID = "#5DB7F5"      # secondary
SKY_LIGHT = "#BFE4FB"    # light fills
SKY_PALE = "#EAF6FF"     # page background
CLOUD = "#FFFFFF"
SUN = "#FFC845"          # small warm highlight (sun / emphasis)
GREEN = "#2E9E6A"
RED = "#D9534F"
GREY = "#7C93AD"
TEXT = "#0E2A47"

SERIES = [SKY, SKY_DEEP, SUN, SKY_MID, "#7A5CC8", "#2E9E6A", "#E5737A", "#94A9C2"]
CLASS_COLORS = {"Economy": SKY, "Business": SKY_DEEP}

# ----------------------------------------------------------------------------- SVG artwork
PLANE_PATH = ("M0,-10 C1.6,-10 2,-8 2,-6 L2,-2 L10,3 L10,5.5 L2,3 L2,7 L4.5,9 L4.5,10.5 L0,9.5 "
              "L-4.5,10.5 L-4.5,9 L-2,7 L-2,3 L-10,5.5 L-10,3 L-2,-2 L-2,-6 C-2,-8 -1.6,-10 0,-10 Z")


def _icon_body(plane_fill: str = CLOUD) -> str:
    return (
        f'<circle cx="32" cy="32" r="30" fill="{SKY}" stroke="{CLOUD}" stroke-width="3"/>'
        f'<ellipse cx="20" cy="44" rx="10" ry="4.5" fill="{CLOUD}" opacity=".85"/>'
        f'<ellipse cx="27" cy="41" rx="7" ry="5" fill="{CLOUD}" opacity=".85"/>'
        f'<path d="M10,50 Q30,30 46,20" fill="none" stroke="{CLOUD}" stroke-width="2" '
        'stroke-dasharray="3 3" stroke-linecap="round"/>'
        f'<g transform="translate(44 21) rotate(50) scale(1.25)"><path d="{PLANE_PATH}" fill="{plane_fill}"/></g>')


ICON_SVG = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">{_icon_body()}</svg>'

LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 250 64">'
    f'<g>{_icon_body()}</g>'
    '<text x="74" y="42" font-family="Segoe UI, Arial, sans-serif" font-size="30" font-weight="800" '
    f'fill="{CLOUD}">Fare<tspan fill="{SKY_LIGHT}">Cast</tspan></text></svg>')

_CLOUD = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 50">'
    '<ellipse cx="35" cy="32" rx="30" ry="14" fill="#FFFFFF"/><ellipse cx="62" cy="22" rx="24" ry="18" fill="#FFFFFF"/>'
    '<ellipse cx="88" cy="32" rx="26" ry="13" fill="#FFFFFF"/></svg>')

_FLIGHT_PATH = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 140">'
    '<path d="M10,125 C120,120 220,80 330,30" fill="none" stroke="#FFFFFF" stroke-width="3" '
    'stroke-dasharray="8 8" stroke-linecap="round" opacity=".9"/>'
    '<circle cx="10" cy="125" r="6" fill="#FFFFFF"/>'
    f'<g transform="translate(355 20) rotate(62) scale(2.4)"><path d="{PLANE_PATH}" fill="#FFFFFF"/></g></svg>')


def svg_uri(svg: str) -> str:
    # Streamlit's HTML sanitiser strips inline <svg>; data-URI images are kept.
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


# ----------------------------------------------------------------------------- CSS
GLOBAL_CSS = f"""
<style>
h1 {{ color: {SKY_DEEP} !important; }}
h1::after {{
  content: ""; display: block; width: 90px; height: 4px; margin-top: .35rem; border-radius: 2px;
  background: repeating-linear-gradient(90deg, {SKY} 0 12px, transparent 12px 18px);
}}
h2, h3, h4, h5 {{ color: {SKY_DEEP}; }}
[data-testid="stMetric"] {{
  background: #FFFFFF; border: 1px solid #CFE6F8; border-left: 5px solid {SKY};
  border-radius: .7rem; padding: .7rem 1rem; box-shadow: 0 2px 6px rgba(30,143,225,.08);
}}
[data-testid="stMetricLabel"] {{ color: {SKY}; font-weight: 600; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background: #FFFFFF; }}
.stTabs [aria-selected="true"] {{ color: {SKY} !important; }}
.fc-card {{ border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; background: #FFFFFF;
           border: 1px solid #CFE6F8; }}
.fc-card .t {{ font-weight: 700; color: {SKY_DEEP}; margin-bottom: 4px; }}
.fc-card .b {{ color: {TEXT}; font-size: .96rem; }}
</style>
"""

HERO_HTML = f"""<div style="background: linear-gradient(180deg, {SKY} 0%, {SKY_MID} 60%, {SKY_LIGHT} 100%);
            border-radius: 18px; padding: 30px 32px 34px; color: #FFFFFF; position: relative; overflow: hidden;
            box-shadow: 0 8px 22px rgba(30,143,225,.25);">
  <img src="{svg_uri(_CLOUD)}" width="150" alt="" style="position:absolute; right:250px; top:14px; opacity:.55;" />
  <img src="{svg_uri(_CLOUD)}" width="110" alt="" style="position:absolute; right:40px; bottom:8px; opacity:.7;" />
  <img src="{svg_uri(_CLOUD)}" width="90" alt="" style="position:absolute; left:46%; bottom:-6px; opacity:.45;" />
  <img src="{svg_uri(_FLIGHT_PATH)}" width="340" alt="" style="position:absolute; right:12px; top:8px; opacity:.95;" />
  <div style="display:flex; align-items:center; gap:22px; flex-wrap:wrap; position:relative;">
    <img src="{svg_uri(ICON_SVG)}" width="84" height="84" alt="" />
    <div style="flex:0 1 470px; min-width:240px; max-width:470px;">
      <div style="font-size:2.4rem; font-weight:800; line-height:1.1; text-shadow:0 2px 6px rgba(10,77,140,.25);">
        Fare<span style="color:{SKY_DEEP};">Cast</span></div>
      <div style="font-size:1.08rem; margin-top:8px; color:#F4FAFF; text-shadow:0 1px 3px rgba(10,77,140,.25);">
        Flight price intelligence: how fares vary by route, airline, timing and booking window &mdash;
        and whether a quoted fare looks high or low against history.
      </div>
    </div>
  </div>
</div>
"""

KIND_STYLE = {
    "up": (RED, ":material/trending_up:", "#FDF1F0"),
    "down": (GREEN, ":material/trending_down:", "#EEF9F3"),
    "warning": ("#C98A00", ":material/warning:", "#FFF8E6"),
    "info": (SKY, ":material/flight:", "#EEF7FE"),
}
