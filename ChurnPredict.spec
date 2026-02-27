# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [('D:\\Python\\Lib\\site-packages\\xgboost\\VERSION', 'xgboost'), ('telco_churn_pipeline.joblib', '.'), ('final_feature_names.joblib', '.'), ('churn_predictions.db', '.'), ('LOGO FONT BLACK.png', '.')]
binaries = [('D:\\Python\\Lib\\site-packages\\xgboost\\lib\\xgboost.dll', 'xgboost\\lib')]
hiddenimports = ['xgboost', 'xgboost.core', 'xgboost.sklearn']
tmp_ret = collect_all('sklearn')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ChurnPredict',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ChurnPredict',
)
