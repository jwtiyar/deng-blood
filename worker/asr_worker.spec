# -*- mode: python ; coding: utf-8 -*-
"""Slim headless PyInstaller onedir spec for deng-blood's offline ASR worker.

Zero Qt/GUI/HTTP dependencies. Bundles silero_vad_v6.onnx from faster_whisper
plus CTranslate2 and ONNX Runtime native libraries.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

WORKER_DIR = Path(SPECPATH)

datas = collect_data_files("faster_whisper")
binaries = collect_dynamic_libs("ctranslate2") + collect_dynamic_libs("onnxruntime")

hiddenimports = [
    "faster_whisper",
    "ctranslate2",
    "av",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "numpy",
]

excludes = [
    "PySide6",
    "PyQt5",
    "PyQt6",
    "tkinter",
    "sounddevice",
    "torch",
    "tensorflow",
    "webview",
    "fastapi",
    "uvicorn",
    "pytest",
    "IPython",
    "jupyter",
    "matplotlib",
    "scipy",
]

a = Analysis(
    [str(WORKER_DIR / "asr_worker.py")],
    pathex=[str(WORKER_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="asr-worker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="asr-worker",
)
