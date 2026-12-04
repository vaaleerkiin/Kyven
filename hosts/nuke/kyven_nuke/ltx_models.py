"""LTX file locations, access links and a one-operation read token."""
from __future__ import annotations

import html
from pathlib import Path

from kyven.ltx_alpha import assets
from kyven_nuke import config


def choose_install(model, *, source=None, precision=None, manual=False, failure=""):
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
    except ImportError:
        from PySide2 import QtCore, QtGui, QtWidgets

    mid = model["model_id"]
    dialog = QtWidgets.QDialog(QtWidgets.QApplication.activeWindow())
    dialog.setWindowTitle(f"Kyven Model Manager · {model['display_name']}")
    dialog.setMinimumWidth(720)
    layout = QtWidgets.QVBoxLayout(dialog)
    models_dir = Path(model.get("models_dir") or config.models_dir())
    storage = assets.managed_models(models_dir)
    if failure:
        reason = QtWidgets.QLabel(f"Installation failed. {html.escape(failure)}")
        reason.setWordWrap(True)
        layout.addWidget(reason)
    layout.addWidget(QtWidgets.QLabel("Transformer precision"))
    variant = QtWidgets.QComboBox()
    selected = precision or model.get("precision") or assets.selected_precision(models_dir, mid)
    for key, label in (("int8", "INT8 ConvRot (default)"), ("nvfp4", "NVFP4 (4-bit)"), ("bf16", "BF16 (16-bit)")):
        size = assets.weights(mid, key)["transformer"].size / 1e9
        variant.addItem(f"{label} · {size:.1f} GB", key)
    variant.setCurrentIndex(max(0, variant.findData(selected)))
    layout.addWidget(variant)
    mode = QtWidgets.QCheckBox("Manual Setup")
    mode.setChecked(manual)
    layout.addWidget(mode)
    help_text = QtWidgets.QLabel(
        "Install prepares Kyven’s private LTX runtime and downloads missing weights. "
        "Use a Hugging Face read token with access to the model pages below. "
        "<a href='https://huggingface.co/settings/tokens'>Create a read token</a>.")
    help_text.setOpenExternalLinks(True)
    help_text.setWordWrap(True)
    layout.addWidget(help_text)
    manual_help = QtWidgets.QLabel(
        "Open each missing file on Hugging Face and save it in the folder shown below. "
        "Keep the filename. Click Verify Local Files when all four files are in place. "
        "Kyven checks the files and sets up its worker if needed.")
    manual_help.setWordWrap(True)
    layout.addWidget(manual_help)
    token = QtWidgets.QLineEdit()
    token.setEchoMode(QtWidgets.QLineEdit.Password)
    token.setPlaceholderText("Hugging Face read token, or use the server’s HF_TOKEN")
    layout.addWidget(token)
    layout.addWidget(QtWidgets.QLabel("Existing weights folder (optional)"))
    row = QtWidgets.QHBoxLayout()
    initial = source or model.get("library_folder") or assets.preferred_source(models_dir, mid)
    folder = QtWidgets.QLineEdit("" if Path(initial) == storage else str(initial))
    folder.setPlaceholderText(f"Kyven storage: {storage}")
    browse = QtWidgets.QPushButton("Browse…")
    row.addWidget(folder)
    row.addWidget(browse)
    layout.addLayout(row)
    files = QtWidgets.QTextBrowser()
    files.setOpenLinks(False)
    files.setMinimumHeight(265)
    layout.addWidget(files)
    actions = QtWidgets.QHBoxLayout()
    install = QtWidgets.QPushButton("Install")
    install.setDefault(True)
    browse.setAutoDefault(False)
    cancel = QtWidgets.QPushButton("Cancel")
    cancel.setAutoDefault(False)
    for button in (install, cancel):
        actions.addWidget(button)
    layout.addLayout(actions)
    chosen = {}
    destinations = {}

    def refresh():
        value = folder.text().strip()
        valid = not value or (Path(value).is_absolute() and (Path(value) == storage or Path(value).is_dir()))
        rows = assets.file_rows(value if valid else storage, mid, models_dir, variant.currentData())
        destinations.clear()
        missing = sum(item["size"] for item in rows if item["state"] != "present")
        lines = [f"<b>{missing / 1e9:.2f} GB of missing weights</b>"]
        for item in rows:
            path = Path(item["destination"])
            role = item["role"]
            destinations[role] = path.parent
            state = "found · verified on install" if item["state"] == "present" else item["state"]
            found = item.get("found")
            location = (f"<br>Found at {html.escape(found)}" if found and Path(found) != path else "")
            lines.append(f"<p><b>{html.escape(path.name)}</b> · {item['size']/1e9:.2f} GB · {state}<br>"
                         f"<a href='{item['download_url']}'>Download file</a> · <a href='{item['url']}'>File page</a> · "
                         f"<a href='{item['access_url']}'>Model access</a><br>"
                         f"Save to <a href='folder:{role}'>{html.escape(str(path.parent))}</a>{location}</p>")
        files.setHtml("".join(lines))
        local_only = mode.isChecked()
        token.setVisible(not local_only)
        help_text.setVisible(not local_only)
        manual_help.setVisible(local_only)
        install.setText("Verify Local Files" if local_only else "Install")
        install.setEnabled(valid)
        install.setToolTip("" if valid else "Select an existing weights folder or clear the field for Kyven storage.")

    def open_link(url):
        if url.scheme() == "folder":
            path = destinations[url.path()]
            if path.is_relative_to(storage):
                path.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
        elif url.scheme() == "https" and url.host() == "huggingface.co":
            QtGui.QDesktopServices.openUrl(url)

    def select_folder():
        path = QtWidgets.QFileDialog.getExistingDirectory(dialog, "Select an existing weights folder", folder.text())
        if path:
            folder.setText(path)

    def accept():
        chosen.update(source=folder.text().strip() or str(storage), precision=variant.currentData(),
                      download_missing=not mode.isChecked(), license_accepted=not mode.isChecked(),
                      hf_token=None if mode.isChecked() else token.text().strip() or None)
        token.clear()
        dialog.accept()

    folder.textChanged.connect(lambda *_: refresh())
    variant.currentIndexChanged.connect(lambda *_: refresh())
    mode.toggled.connect(lambda *_: refresh())
    browse.clicked.connect(select_folder)
    files.anchorClicked.connect(open_link)
    install.clicked.connect(accept)
    cancel.clicked.connect(dialog.reject)
    refresh()
    (variant if manual else token).setFocus()
    (dialog.exec if hasattr(dialog, "exec") else dialog.exec_)()
    token.clear()
    return chosen or None
