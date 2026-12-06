"""Shared Kyven visual identity for the Nuke host adapter."""

from __future__ import annotations

import webbrowser
from html import escape
from pathlib import Path
from typing import Any

from kyven_nuke.knob_tools import suspend_callbacks

PROJECT_URL = "https://github.com/vaaleerkiin/Kyven"
LOGO_PATH = Path(__file__).resolve().parents[1] / "icons" / "kyven_logo.png"


def open_project_page() -> None:
    """Open the Kyven project page in the user's default browser."""

    webbrowser.open(PROJECT_URL)


def logo_markup() -> str:
    """Return compact rich text used at the top of every Kyven node."""

    # Nuke's Qt rich-text renderer accepts a native absolute path here, but displays
    # a broken-document icon for a file:// URI on Windows.
    logo_path = LOGO_PATH.resolve().as_posix()
    return f'<a href="{PROJECT_URL}" title="Open Kyven on GitHub"><img src="{logo_path}" width="28" height="28"></a>'


def title_markup(title: str, detail: str = "") -> str:
    text = f'<font size="5" color="#dce9f2"><b>KYVEN / {escape(title.upper())}</b></font>'
    if detail:
        text += f'<br><font color="#91a3b0">{escape(detail)}</font>'
    return text


def compact_header(node: Any, nuke: Any) -> None:
    node["kyven_logo"].setValue(logo_markup())
    if "kyven_title" in node.knobs():
        node["kyven_logo"].clearFlag(nuke.ENDLINE)
        node["kyven_title"].clearFlag(nuke.STARTLINE)
        node["kyven_title"].setFlag(nuke.ENDLINE)


@suspend_callbacks
def add_node_branding(node: Any, nuke: Any) -> None:
    """Add a compact linked logo to the top of a Kyven node."""

    if "kyven_logo" not in node.knobs():
        node.addKnob(nuke.Text_Knob("kyven_logo", "", logo_markup()))
    compact_header(node, nuke)

    if "open_kyven_github" in node.knobs():
        node.removeKnob(node["open_kyven_github"])

    # Existing nodes receive these knobs during upgrade, so explicitly keep them at the top.
    names = list(node.knobs())
    if "kyven" not in names or "kyven_logo" not in names:
        return
    anchor = names.index("kyven")
    tail = [node.knobs()[name] for name in names[anchor + 1 :]]
    for knob in tail:
        node.removeKnob(knob)
    preferred = ("kyven_logo", "kyven_title")
    for name in preferred:
        for knob in tail:
            if knob.name() == name:
                node.addKnob(knob)
    for knob in tail:
        if knob.name() not in preferred:
            node.addKnob(knob)
