"""
history.py — Render line charts and build LINE Flex Messages.

Flow per request:
  DB query → matplotlib PNG → stored in memory cache (_chart_cache)
  → FastAPI /chart/{key} serves the PNG publicly via ngrok
  → Flex Message bubble embeds image URL + summary rows in one card

No external image host needed. The cache holds up to 10 charts;
oldest entry is dropped when the limit is exceeded.
"""

import io
import uuid
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, safe for server use
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

from config import settings
from db.database import get_readings_7d, get_readings_30d
from notification.builders.messages import (
    summary_7d_msg, summary_30d_msg, NOT_ENOUGH_DATA, TREND_LABEL,
)

# In-memory chart cache: uuid key → PNG bytes
_chart_cache: dict[str, bytes] = {}



# Public API

def build_7d() -> tuple[dict | None, str]:
    """
    Returns (flex_dict, summary_text).
    flex_dict is None if there is not enough data.
    """
    rows = get_readings_7d()
    if len(rows) < 2:
        return None, NOT_ENOUGH_DATA

    times  = [datetime.fromisoformat(r["capture_at"]) for r in rows]
    levels = [r["water_level"] for r in rows]
    max_l, min_l = max(levels), min(levels)
    trend  = _overall_trend(levels)

    key = _store_chart(_render_chart(
        times=times, values=levels,
        title="Water Level — Last 7 Days",
        color="#2196F3", date_fmt="%d/%m %H:%M", max_ticks=8,
    ))
    flex = _build_flex(
        image_url=f"{settings.public_base_url}/chart/{key}",
        title="📈 7-Day History",
        header_color="#1565C0",
        rows=[
            ("Max",   f"{max_l:.2f} m"),
            ("Min",   f"{min_l:.2f} m"),
            ("Trend", TREND_LABEL.get(trend, "➡️ Stable")),
        ],
    )
    return flex, summary_7d_msg(max_l, min_l, trend)


def build_30d() -> tuple[dict | None, str]:
    """
    Returns (flex_dict, summary_text).
    flex_dict is None if there is not enough data.
    """
    rows = get_readings_30d()
    if len(rows) < 2:
        return None, NOT_ENOUGH_DATA

    times       = [datetime.strptime(r["day"], "%Y-%m-%d") for r in rows]
    avg_levels  = [round(r["avg_level"], 2) for r in rows]
    max_l       = max(r["max_level"] for r in rows)
    overall_avg = round(sum(avg_levels) / len(avg_levels), 2)
    trend       = _overall_trend(avg_levels)

    key = _store_chart(_render_chart(
        times=times, values=avg_levels,
        title="Water Level — Last 30 Days (Daily Avg)",
        color="#2E7D32", date_fmt="%d/%m", max_ticks=8,
    ))
    flex = _build_flex(
        image_url=f"{settings.public_base_url}/chart/{key}",
        title="📊 30-Day History",
        header_color="#1B5E20",
        rows=[
            ("Average", f"{overall_avg:.2f} m"),
            ("Max",     f"{max_l:.2f} m"),
            ("Trend",   TREND_LABEL.get(trend, "➡️ Stable")),
        ],
    )
    return flex, summary_30d_msg(overall_avg, max_l, trend)


def get_chart_bytes(key: str) -> bytes | None:
    """Called by the FastAPI /chart/{key} endpoint to serve the PNG."""
    return _chart_cache.get(key)



# Chart rendering

def _render_chart(
    times: list[datetime],
    values: list[float],
    title: str,
    color: str,
    date_fmt: str,
    max_ticks: int,
) -> bytes:
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    ax.plot(times, values, color=color, linewidth=2, zorder=3)
    ax.fill_between(times, values, min(values), alpha=0.15, color=color)

    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")

    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=max_ticks))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    plt.xticks(rotation=30, ha="right", fontsize=7, color="#666666")
    plt.yticks(fontsize=8, color="#666666")
    ax.set_ylabel("Level (m)", fontsize=8, color="#666666")
    ax.set_title(title, fontsize=10, fontweight="bold", color="#333333", pad=10)

    # Annotate max and min points directly on the chart
    max_v, min_v = max(values), min(values)
    ax.annotate(f"{max_v:.1f}", xy=(times[values.index(max_v)], max_v),
                fontsize=7, color=color, ha="center", va="bottom")
    ax.annotate(f"{min_v:.1f}", xy=(times[values.index(min_v)], min_v),
                fontsize=7, color="#E53935", ha="center", va="top")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.read()



# Flex Message builder

def _build_flex(
    image_url: str,
    title: str,
    header_color: str,
    rows: list[tuple[str, str]],
) -> dict:
    """
    One bubble with:
      - Coloured header bar with title
      - Chart image (hero)
      - Summary rows (label / value pairs) with thin dividers
    """
    summary_components = []
    for label, value in rows:
        summary_components.append({
            "type": "box", "layout": "horizontal",
            "contents": [
                {"type": "text", "text": label,
                 "size": "sm", "color": "#888888", "flex": 2},
                {"type": "text", "text": value,
                 "size": "sm", "color": "#333333", "weight": "bold",
                 "flex": 3, "align": "end"},
            ],
        })
        summary_components.append({
            "type": "separator", "margin": "sm", "color": "#EEEEEE",
        })

    return {
        "type": "bubble", "size": "kilo",
        "header": {
            "type": "box", "layout": "vertical",
            "backgroundColor": header_color, "paddingAll": "10px",
            "contents": [{"type": "text", "text": title,
                           "color": "#FFFFFF", "weight": "bold", "size": "sm"}],
        },
        "hero": {
            "type": "image", "url": image_url,
            "size": "full", "aspectMode": "fit", "aspectRatio": "5:3",
        },
        "body": {
            "type": "box", "layout": "vertical",
            "spacing": "sm", "paddingAll": "12px",
            "contents": summary_components,
        },
    }



# Helpers

def _store_chart(png_bytes: bytes) -> str:
    """Store PNG bytes in cache and return the access key."""
    key = uuid.uuid4().hex
    _chart_cache[key] = png_bytes
    if len(_chart_cache) > 10:   # evict oldest entry to cap memory use
        del _chart_cache[next(iter(_chart_cache))]
    return key


def _overall_trend(values: list[float]) -> str:
    """Compare first and last value to determine overall direction."""
    if len(values) < 2:
        return "stable"
    delta = values[-1] - values[0]
    if delta > 0.5:  return "rising"
    if delta < -0.5: return "falling"
    return "stable"