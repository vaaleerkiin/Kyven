"""Exercise the real LTX setup widgets in Nuke's offscreen Qt terminal."""
import sys
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import ltx_models

from kyven.ltx_alpha import assets, runtime


def check_dialog(models, precision, manual=False, recovery=False):
    errors = []

    def submit():
        dialog = QtWidgets.QApplication.activeModalWidget()
        try:
            combo = dialog.findChild(QtWidgets.QComboBox)
            assert [combo.itemData(i) for i in range(combo.count())] == ["int8", "nvfp4", "bf16"]
            assert combo.currentData() == (precision if recovery else "int8")
            combo.setCurrentIndex(combo.findData(precision))
            mode = dialog.findChild(QtWidgets.QCheckBox)
            assert mode.isChecked() == recovery
            mode.setChecked(manual)
            token = next(w for w in dialog.findChildren(QtWidgets.QLineEdit)
                         if w.echoMode() == QtWidgets.QLineEdit.Password)
            assert token.isVisible() == (not manual)
            token.setText("hf_test_fixture")
            browser = dialog.findChild(QtWidgets.QTextBrowser)
            weight = assets.weights(runtime.INPAINT_ID, precision)["transformer"]
            assert weight.url("resolve") in browser.toHtml()
            assert str(models / "ltx" / "diffusion_models") in browser.toPlainText()
            assert "folder:transformer" in browser.toHtml() and Path(weight.file).name in browser.toPlainText()
            action = "Verify Local Files" if manual else "Install"
            next(b for b in dialog.findChildren(QtWidgets.QPushButton) if b.text() == action).click()
        except Exception as error:  # noqa: BLE001 - close the Qt dialog and re-raise in the test
            errors.append(error)
            if dialog is not None:
                dialog.reject()

    QtCore.QTimer.singleShot(0, submit)
    model = {"model_id": runtime.INPAINT_ID, "display_name": "LTX Inpaint (Beta)", "models_dir": str(models)}
    result = ltx_models.choose_install(model, precision=precision if recovery else None,
                                       manual=recovery, failure="Download interrupted" if recovery else "")
    if errors:
        raise errors[0]
    assert result == {"source": str(models / "ltx"), "precision": precision, "download_missing": not manual,
                      "license_accepted": not manual, "hf_token": None if manual else "hf_test_fixture"}


with tempfile.TemporaryDirectory() as work:
    models = Path(work) / "models"
    check_dialog(models, "int8")
    check_dialog(models, "nvfp4")
    check_dialog(models, "bf16", manual=True, recovery=True)
print("LTX Model Manager Qt checks passed", flush=True)
