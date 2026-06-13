# -*- mode: python ; coding: utf-8 -*-
import os
import sys
import mediapipe

block_cipher = None

# Get mediapipe package path
mp_dir = os.path.dirname(mediapipe.__file__)

added_files = [
    ('models/hand_landmarker.task', 'models'),
    ('models/face_landmarker.task', 'models'),
    ('hand_data.csv', '.'),
    # Bundle the entire mediapipe folder to ensure all .tflite, .binarypb and other resources are present
    (mp_dir, 'mediapipe'),
]

a = Analysis(
    ['narutocam.py'],
    pathex=[],
    binaries=[],
    datas=added_files,
    hiddenimports=[
        'mediapipe',
        'cv2',
        'numpy',
        'pyvirtualcam',
        'PyQt6',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='NarutoCam',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
