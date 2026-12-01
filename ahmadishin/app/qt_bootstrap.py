from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_qt() -> Path | None:
    try:
        import PyQt5
    except ImportError:
        return None

    base = Path(PyQt5.__file__).resolve().parent
    qt5 = base / "Qt5"
    plugins = qt5 / "plugins"
    platforms = plugins / "platforms"

    if not platforms.is_dir():
        return None

    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
    os.environ["QT_PLUGIN_PATH"] = str(plugins)

    bin_dir = qt5 / "bin"
    if bin_dir.is_dir():
        current = os.environ.get("PATH", "")
        if str(bin_dir) not in current:
            os.environ["PATH"] = str(bin_dir) + os.pathsep + current
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
    return platforms


def ensure_platform() -> None:
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    if sys.platform == "win32" and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ.setdefault("QT_QPA_PLATFORM", "windows")