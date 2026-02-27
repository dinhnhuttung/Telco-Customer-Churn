# -*- coding: utf-8 -*-
"""
TELCO CUSTOMER CHURN PREDICTION - DESKTOP APP (ttkbootstrap)

Run:
    python app.py

Required (same folder):
    - telco_churn_pipeline.joblib   (recommended)
      OR telco_churn_model.pkl
Optional:
    - logo.png
"""
import sklearn.pipeline
import sklearn.compose
import sklearn.impute
import sklearn.preprocessing

import os
import sys
import json
import sqlite3
import warnings
from datetime import datetime
import types

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext

import numpy as np
import pandas as pd
import joblib

# --- sklearn imports (needed for unpickling) ---
from sklearn.base import BaseEstimator, TransformerMixin

# --- xgboost import (needed for unpickling if your model is XGBoost) ---
try:
    import xgboost  # noqa: F401
except Exception as e:
    _XGBOOST_IMPORT_ERROR = str(e)
else:
    _XGBOOST_IMPORT_ERROR = None

# -------------------- Pillow / ttkbootstrap compatibility patches --------------------
try:
    from PIL import Image  # Pillow
    if not hasattr(Image, "CUBIC") and hasattr(Image, "BICUBIC"):
        Image.CUBIC = Image.BICUBIC
except Exception:
    pass

# ToolTip / Meter location differs by ttkbootstrap version
ToolTip = None
Meter = None
try:
    from ttkbootstrap.widgets import ToolTip as _ToolTip, Meter as _Meter
    ToolTip = _ToolTip
    Meter = _Meter
except Exception:
    try:
        from ttkbootstrap.tooltip import ToolTip as _ToolTip
        ToolTip = _ToolTip
    except Exception:
        ToolTip = None
    try:
        from ttkbootstrap.widgets import Meter as _Meter
        Meter = _Meter
    except Exception:
        Meter = None

from ttkbootstrap import Style
from ttkbootstrap.constants import *

warnings.filterwarnings(
    "ignore",
    message="Found unknown categories in columns",
    category=UserWarning,
    module="sklearn",
)

# ==================== PATH HELPERS ====================
def get_base_dir() -> str:
    """
    If user runs from .../__pycache__/app.py, we still want resources in project folder.
    """
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base = os.getcwd()
    if os.path.basename(base).lower() == "__pycache__":
        base = os.path.dirname(base)
    return base

BASE_DIR = get_base_dir()

def rpath(name: str) -> str:
    return os.path.join(BASE_DIR, name)


# =============================================================================
#  IMPORTANT: Custom transformer must exist at top-level for joblib/pickle load
# =============================================================================
class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    MUST match the class name used when training/saving pipeline.
    """

    def __init__(self):
        self.mc_q75_ = None
        self.ten_q50_ = None

        self.service_cols_ = [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]

        self.service_map_ = {
            "Yes": 1, "No": 0,
            "No internet service": 0, "No phone service": 0,
            "Fiber optic": 1, "DSL": 1,
            # InternetService might be "No"
            "No": 0,
        }
        self.contract_map_ = {"Month-to-month": 1, "One year": 12, "Two year": 24}

    def fit(self, X, y=None):
        # Helpful for deployment schema alignment (like in training script)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        else:
            self.feature_names_in_ = np.array([f"x{i}" for i in range(X.shape[1])], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)

        X_ = X.copy()

        if "TotalCharges" in X_.columns:
            X_["TotalCharges"] = pd.to_numeric(X_["TotalCharges"], errors="coerce")

        if {"TotalCharges", "MonthlyCharges", "tenure"}.issubset(X_.columns):
            mask = X_["TotalCharges"].isna()
            if mask.any():
                X_.loc[mask, "TotalCharges"] = X_.loc[mask, "MonthlyCharges"] * X_.loc[mask, "tenure"]
                X_["TotalCharges"] = X_["TotalCharges"].fillna(0)

        self.mc_q75_ = X_["MonthlyCharges"].quantile(0.75) if "MonthlyCharges" in X_.columns else 0.0
        self.ten_q50_ = X_["tenure"].quantile(0.50) if "tenure" in X_.columns else 0.0
        return self

    def transform(self, X):
        df_fe = X.copy()

        if "TotalCharges" in df_fe.columns:
            df_fe["TotalCharges"] = pd.to_numeric(df_fe["TotalCharges"], errors="coerce")

        if {"TotalCharges", "MonthlyCharges", "tenure"}.issubset(df_fe.columns):
            mask = df_fe["TotalCharges"].isna()
            if mask.any():
                df_fe.loc[mask, "TotalCharges"] = df_fe.loc[mask, "MonthlyCharges"] * df_fe.loc[mask, "tenure"]
                df_fe["TotalCharges"] = df_fe["TotalCharges"].fillna(0)

        # tenure_group
        if "tenure" in df_fe.columns:
            df_fe["tenure_group"] = pd.cut(
                df_fe["tenure"],
                bins=[-1, 6, 12, 24, 48, 100],
                labels=["0-6", "7-12", "13-24", "25-48", "49+"]
            )
        else:
            df_fe["tenure_group"] = np.nan

        # avg_monthly_spend
        if {"TotalCharges", "tenure"}.issubset(df_fe.columns):
            df_fe["avg_monthly_spend"] = np.where(
                df_fe["tenure"] > 0,
                df_fe["TotalCharges"] / df_fe["tenure"],
                0.0
            )
        else:
            df_fe["avg_monthly_spend"] = 0.0

        # binary service cols
        for c in self.service_cols_:
            if c in df_fe.columns:
                df_fe[f"{c}_binary"] = df_fe[c].map(self.service_map_).fillna(0).astype(int)
            else:
                df_fe[f"{c}_binary"] = 0

        df_fe["total_services"] = df_fe[[f"{c}_binary" for c in self.service_cols_]].sum(axis=1)

        # auto_pay
        if "PaymentMethod" in df_fe.columns:
            df_fe["auto_pay"] = df_fe["PaymentMethod"].apply(
                lambda x: 0 if isinstance(x, str) and "Electronic check" in x else 1
            )
        else:
            df_fe["auto_pay"] = 0

        # security/streaming packages
        sec_cols = ["OnlineSecurity_binary", "OnlineBackup_binary", "DeviceProtection_binary", "TechSupport_binary"]
        df_fe["security_package"] = df_fe[sec_cols].sum(axis=1)

        st_cols = ["StreamingTV_binary", "StreamingMovies_binary"]
        df_fe["streaming_services"] = df_fe[st_cols].sum(axis=1)

        # family
        if {"Partner", "Dependents"}.issubset(df_fe.columns):
            df_fe["has_family"] = ((df_fe["Partner"] == "Yes") | (df_fe["Dependents"] == "Yes")).astype(int)
        else:
            df_fe["has_family"] = 0

        # contract months + ratio
        if "Contract" in df_fe.columns:
            df_fe["contract_months"] = df_fe["Contract"].map(self.contract_map_).fillna(1).astype(int)
        else:
            df_fe["contract_months"] = 1

        if "tenure" in df_fe.columns:
            df_fe["tenure_contract_ratio"] = df_fe["tenure"] / df_fe["contract_months"]
        else:
            df_fe["tenure_contract_ratio"] = 0.0

        # high_value
        if {"MonthlyCharges", "tenure"}.issubset(df_fe.columns):
            q75 = self.mc_q75_ if self.mc_q75_ is not None else 0.0
            q50 = self.ten_q50_ if self.ten_q50_ is not None else 0.0
            df_fe["high_value"] = ((df_fe["MonthlyCharges"] > q75) & (df_fe["tenure"] > q50)).astype(int)
        else:
            df_fe["high_value"] = 0

        # risk_score
        df_fe["risk_score"] = (
            (df_fe.get("Contract", "") == "Month-to-month").astype(int) * 3
            + (df_fe.get("PaymentMethod", "") == "Electronic check").astype(int) * 2
            + (df_fe.get("tenure", 0) < 12).astype(int) * 2
            + (df_fe.get("InternetService", "") == "Fiber optic").astype(int) * 1
            + (df_fe.get("TechSupport_binary", 0) == 0).astype(int) * 1
        )

        # logs
        df_fe["MonthlyCharges_log"] = np.log1p(df_fe.get("MonthlyCharges", 0))
        df_fe["TotalCharges_log"] = np.log1p(df_fe.get("TotalCharges", 0))
        df_fe["tenure_log"] = np.log1p(df_fe.get("tenure", 0))
        df_fe["avg_monthly_spend_log"] = np.log1p(df_fe.get("avg_monthly_spend", 0))

        return df_fe


# -------------------------------------------------------------------------
# Aliases for safe unpickling if the model was trained with telco_features.py
# or other module names (common in deployment).
# -------------------------------------------------------------------------
def _register_unpickle_aliases():
    # alias "telco_features.TelcoFeatureEngineer" -> our in-file class
    m = types.ModuleType("telco_features")
    m.TelcoFeatureEngineer = TelcoFeatureEngineer
    sys.modules.setdefault("telco_features", m)

_register_unpickle_aliases()


# ==================== DATA PROCESSOR ====================
class DataProcessor:
    """
    Clean input + normalize categories (RAW schema).
    """

    RAW_COLS = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges"
    ]

    VALID = {
        "gender": {"Male", "Female"},
        "Partner": {"Yes", "No"},
        "Dependents": {"Yes", "No"},
        "PhoneService": {"Yes", "No"},
        "MultipleLines": {"Yes", "No", "No phone service"},
        "InternetService": {"DSL", "Fiber optic", "No"},
        "OnlineSecurity": {"Yes", "No", "No internet service"},
        "OnlineBackup": {"Yes", "No", "No internet service"},
        "DeviceProtection": {"Yes", "No", "No internet service"},
        "TechSupport": {"Yes", "No", "No internet service"},
        "StreamingTV": {"Yes", "No", "No internet service"},
        "StreamingMovies": {"Yes", "No", "No internet service"},
        "Contract": {"Month-to-month", "One year", "Two year"},
        "PaperlessBilling": {"Yes", "No"},
        "PaymentMethod": {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        },
    }

    DEFAULTS = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 0.0,
        "TotalCharges": 0.0,
    }

    @staticmethod
    def _strip_obj(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str).str.strip()
        return df

    def clean_input_df(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = self._strip_obj(df)

        # Ensure raw columns exist
        for c in self.RAW_COLS:
            if c not in df.columns:
                df[c] = self.DEFAULTS[c]

        # Numeric conversions
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).astype(float)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(np.nan).astype(float)

        # If TotalCharges missing -> MonthlyCharges * tenure
        mask = df["TotalCharges"].isna()
        if mask.any():
            df.loc[mask, "TotalCharges"] = (df.loc[mask, "MonthlyCharges"] * df.loc[mask, "tenure"]).fillna(0.0)

        # SeniorCitizen may come as Yes/No
        df["SeniorCitizen"] = df["SeniorCitizen"].replace({"Yes": 1, "No": 0})
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

        # Normalize dependent categories
        df.loc[df["PhoneService"] == "No", "MultipleLines"] = "No phone service"

        no_net = df["InternetService"] == "No"
        for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
            df.loc[no_net, col] = "No internet service"

        # Validate categories
        for col, valid_set in self.VALID.items():
            df[col] = df[col].where(df[col].isin(valid_set), self.DEFAULTS[col])

        return df[self.RAW_COLS].copy()


# ==================== DATABASE MANAGER ====================
class DatabaseManager:
    """SQLite storage for predictions.

    ⚠️ IMPORTANT:
    Nếu bạn đã có sẵn file churn_predictions.db từ phiên bản cũ, câu lệnh
    `CREATE TABLE IF NOT EXISTS` sẽ KHÔNG tự thêm các cột mới.
    Vì vậy ta chạy thêm bước migration để tự động `ALTER TABLE ADD COLUMN`
    (ví dụ cột `error`) nhằm tránh lỗi:
        table predictions has no column named error
    """

    # Superset schema (tương thích ngược/tiến)
    REQUIRED_COLUMNS = {
        "id": "INTEGER PRIMARY KEY AUTOINCREMENT",
        "timestamp": "TEXT NOT NULL",
        "probability": "REAL NOT NULL",
        "prediction": "TEXT NOT NULL",
        "risk_level": "TEXT NOT NULL",
        "tenure": "INTEGER",
        "contract": "TEXT",
        "monthly_charges": "REAL",
        "payment_method": "TEXT",
        "tech_support": "TEXT",
        "internet_service": "TEXT",
        "recommendations": "TEXT",
        "error": "TEXT",

        # Optional/extended fields (không bắt buộc UI dùng)
        "raw_input": "TEXT",
        "top_factors": "TEXT",
        "call_script": "TEXT",
        "email_script": "TEXT",
    }

    def __init__(self, db_path: str = "churn_predictions.db"):
        self.db_path = rpath(db_path)
        self.init_database()

    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        # Tạo bảng theo schema superset (nếu chưa tồn tại)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                probability REAL NOT NULL,
                prediction TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                tenure INTEGER,
                contract TEXT,
                monthly_charges REAL,
                payment_method TEXT,
                tech_support TEXT,
                internet_service TEXT,
                recommendations TEXT,
                error TEXT,
                raw_input TEXT,
                top_factors TEXT,
                call_script TEXT,
                email_script TEXT
            )
            """
        )
        conn.commit()

        # Nếu DB đã tồn tại (schema cũ) -> thêm cột còn thiếu
        self._migrate_schema(conn)

        conn.close()

    def _migrate_schema(self, conn: sqlite3.Connection):
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(predictions)")
        existing_cols = {row[1] for row in cur.fetchall()}  # row[1] = column name

        for col, col_def in self.REQUIRED_COLUMNS.items():
            if col in existing_cols:
                continue

            # ALTER TABLE ADD COLUMN chỉ cần type; tránh NOT NULL/PK khi migrate
            col_type = (col_def.split()[0] if col_def else "TEXT")

            try:
                cur.execute(f"ALTER TABLE predictions ADD COLUMN {col} {col_type}")
            except Exception:
                # Nếu add column fail (hiếm) thì bỏ qua để app vẫn chạy
                pass

        conn.commit()

    def _get_existing_columns(self) -> set[str]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(predictions)")
        cols = {row[1] for row in cur.fetchall()}
        conn.close()
        return cols

    def save_prediction(self, result: dict):
        """Lưu 1 dòng dự đoán. Tự động tương thích schema cũ (chỉ insert cột tồn tại)."""
        cols = self._get_existing_columns()

        payload = {
            "timestamp": result.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "probability": float(result.get("probability", 0.0)),
            "prediction": result.get("prediction", ""),
            "risk_level": result.get("risk_level", ""),
            "tenure": int(result.get("tenure", 0)),
            "contract": result.get("contract", ""),
            "monthly_charges": float(result.get("monthly_charges", 0.0)),
            "payment_method": result.get("payment_method", ""),
            "tech_support": result.get("tech_support", ""),
            "internet_service": result.get("internet_service", ""),
            "recommendations": json.dumps(result.get("recommendations", []), ensure_ascii=False),
            "error": (result.get("_error") or ""),
        }

        # Optional fields (nếu sau này bạn muốn lưu thêm)
        if "raw_input" in result:
            payload["raw_input"] = json.dumps(result.get("raw_input", {}), ensure_ascii=False)
        if "top_factors" in result:
            payload["top_factors"] = json.dumps(result.get("top_factors", []), ensure_ascii=False)
        if "call_script" in result:
            payload["call_script"] = result.get("call_script", "")
        if "email_script" in result:
            payload["email_script"] = result.get("email_script", "")

        insert_cols = [c for c in payload.keys() if c in cols]

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        placeholders = ", ".join(["?"] * len(insert_cols))
        colnames = ", ".join(insert_cols)
        sql = f"INSERT INTO predictions ({colnames}) VALUES ({placeholders})"
        cur.execute(sql, tuple(payload[c] for c in insert_cols))

        conn.commit()
        conn.close()

    def get_recent_predictions(self, limit: int = 50):
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(
            f"SELECT * FROM predictions ORDER BY timestamp DESC LIMIT {int(limit)}",
            conn,
        )
        conn.close()
        return df.to_dict("records") if not df.empty else []

    def get_statistics(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM predictions")
        total = int(cur.fetchone()[0] or 0)

        if total == 0:
            conn.close()
            return {"total_predictions": 0, "churn_rate": 0.0, "high_risk": 0, "revenue_risk": 0.0}

        cur.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'Churn'")
        churn_count = int(cur.fetchone()[0] or 0)
        churn_rate = churn_count / total if total else 0.0

        cur.execute("SELECT COUNT(*) FROM predictions WHERE risk_level = 'High Risk'")
        high_risk = int(cur.fetchone()[0] or 0)

        try:
            cur.execute("SELECT SUM(monthly_charges) FROM predictions WHERE prediction = 'Churn'")
            revenue_risk = float(cur.fetchone()[0] or 0.0)
        except Exception:
            revenue_risk = 0.0

        conn.close()
        return {
            "total_predictions": total,
            "churn_rate": churn_rate,
            "high_risk": high_risk,
            "revenue_risk": revenue_risk,
        }


# ==================== CHURN PREDICTOR ====================
class ChurnPredictor:
    def __init__(self, threshold=0.5):
        self.processor = DataProcessor()
        self.threshold = float(threshold)

        self.model = None
        self.model_path = None
        self.expected_raw_cols = None
        self.load_model()

    def load_model(self):
        candidates = [
            rpath("telco_churn_pipeline.joblib"),
            rpath("telco_churn_model.pkl"),
            rpath("telco_churn_pipeline.pkl"),
        ]
        found = next((p for p in candidates if os.path.exists(p)), None)
        if not found:
            raise FileNotFoundError(
                "Không tìm thấy model. Hãy đặt 1 trong các file sau cùng thư mục:\n"
                "- telco_churn_pipeline.joblib (khuyến nghị)\n"
                "- telco_churn_model.pkl\n"
                "- telco_churn_pipeline.pkl\n"
            )

        # Friendly xgboost note if missing
        if _XGBOOST_IMPORT_ERROR is not None:
            print("⚠️ xgboost import issue:", _XGBOOST_IMPORT_ERROR)

        self.model_path = found

        try:
            self.model = joblib.load(found)
        except ModuleNotFoundError as e:
            # Very common when xgboost isn't installed
            msg = str(e)
            if "xgboost" in msg.lower():
                raise ModuleNotFoundError(
                    "Thiếu thư viện xgboost để load model.\n"
                    "Hãy cài:\n\n"
                    "  pip install xgboost\n"
                ) from e
            raise
        except AttributeError as e:
            # Common when transformer module path differs
            raise AttributeError(
                "Không load được model do thiếu class/đường dẫn class trong pickle.\n"
                "Gợi ý:\n"
                "1) Hãy đảm bảo TelcoFeatureEngineer tồn tại đúng tên.\n"
                "2) Nếu bạn train bằng file telco_features.py, hãy để file đó cùng thư mục app.py\n"
                "   hoặc dùng đúng code app.py này (đã alias telco_features).\n\n"
                f"Chi tiết lỗi: {e}"
            ) from e

        print(f"✓ Loaded model: {os.path.basename(found)}")

        if not hasattr(self.model, "predict_proba"):
            raise TypeError("Model loaded nhưng không có predict_proba(). Hãy dùng classification model/pipeline.")

        # detect expected raw schema to align input
        self.expected_raw_cols = self._detect_expected_raw_columns(self.model)

    @staticmethod
    def _detect_expected_raw_columns(model):
        # best case: training saved expected_raw_columns_
        if hasattr(model, "expected_raw_columns_"):
            try:
                cols = list(model.expected_raw_columns_)
                return cols if cols else None
            except Exception:
                pass

        # pipeline with fe step
        if hasattr(model, "named_steps") and "fe" in getattr(model, "named_steps", {}):
            fe = model.named_steps["fe"]
            if hasattr(fe, "feature_names_in_"):
                try:
                    return list(fe.feature_names_in_)
                except Exception:
                    pass

        # fallback
        if hasattr(model, "feature_names_in_"):
            try:
                return list(model.feature_names_in_)
            except Exception:
                pass

        return None

    @staticmethod
    def get_recommendations(customer: dict) -> list[str]:
        risk = customer["risk_level"]
        recs = []
        if risk == "High Risk":
            if customer.get("Contract") == "Month-to-month":
                recs.append("🎁 Giảm 20% khi cam kết hợp đồng 1 năm")
                recs.append("📦 Tặng 1 tháng miễn phí khi nâng lên One year/Two year")
            if customer.get("PaymentMethod") == "Electronic check":
                recs.append("💳 Giảm $5/tháng khi chuyển sang thanh toán tự động")
            if customer.get("tenure", 0) < 6:
                recs.append("📞 Gọi điện chào mừng + hướng dẫn sử dụng dịch vụ")
            if customer.get("TechSupport") in ["No", "No internet service"]:
                recs.append("🛠️ Tặng Tech Support miễn phí 2-3 tháng")
            recs.append("📧 Gửi ưu đãi cá nhân hóa theo hành vi sử dụng")
        elif risk == "Medium Risk":
            recs.append("📋 Gửi khảo sát mức độ hài lòng")
            recs.append("🎖️ Tặng điểm thưởng thành viên")
            recs.append("📱 Gợi ý bundle thêm dịch vụ để tăng gắn bó")
        else:
            recs.append("👍 Cảm ơn khách hàng đã gắn bó")
            recs.append("👥 Mời tham gia chương trình giới thiệu bạn bè")
            recs.append("🎉 Ưu đãi riêng cho khách hàng lâu năm")
        return recs

    def predict(self, customer_data: dict) -> dict:
        df_in = pd.DataFrame([customer_data])
        df_raw = self.processor.clean_input_df(df_in)

        err = None
        proba = None

        try:
            # align columns to model schema if available
            if self.expected_raw_cols:
                X = df_raw.reindex(columns=self.expected_raw_cols)
            else:
                X = df_raw[self.processor.RAW_COLS].copy()

            proba = float(self.model.predict_proba(X)[0, 1])
        except Exception as e:
            err = str(e)
            proba = None

        # fallback for UI continuity, but show debug
        if proba is None or not np.isfinite(proba):
            proba = 0.5

        prediction = "Churn" if proba >= self.threshold else "Stay"
        if proba < 0.3:
            risk_level = "Low Risk"
        elif proba < 0.6:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"

        recs = self.get_recommendations(
            {
                "risk_level": risk_level,
                "Contract": df_raw.loc[0, "Contract"],
                "PaymentMethod": df_raw.loc[0, "PaymentMethod"],
                "tenure": int(df_raw.loc[0, "tenure"]),
                "TechSupport": df_raw.loc[0, "TechSupport"],
                "InternetService": df_raw.loc[0, "InternetService"],
            }
        )

        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "probability": float(proba),
            "prediction": prediction,
            "risk_level": risk_level,
            "recommendations": recs,
            "tenure": int(df_raw.loc[0, "tenure"]),
            "contract": str(df_raw.loc[0, "Contract"]),
            "monthly_charges": float(df_raw.loc[0, "MonthlyCharges"]),
            "payment_method": str(df_raw.loc[0, "PaymentMethod"]),
            "tech_support": str(df_raw.loc[0, "TechSupport"]),
            "internet_service": str(df_raw.loc[0, "InternetService"]),
            "_error": err,
        }


# ==================== MAIN APPLICATION ====================
class TelcoChurnApp:
    def __init__(self, root: tk.Tk, style: Style):
        self.root = root
        self.style = style

        self.root.title("Telco Customer Churn Prediction - AI Edition")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 720)

        self.colors = {
            "primary": self.style.colors.primary,
            "secondary": self.style.colors.secondary,
            "success": self.style.colors.success,
            "info": self.style.colors.info,
            "warning": self.style.colors.warning,
            "danger": self.style.colors.danger,
            "light": self.style.colors.light,
            "dark": self.style.colors.dark,
            "bg": self.style.colors.bg,
            "fg": self.style.colors.fg,
        }

        self.processor = DataProcessor()
        self.db = DatabaseManager()

        try:
            self.predictor = ChurnPredictor(threshold=0.5)
        except Exception as e:
            messagebox.showerror("Model Error", f"Không load được model:\n{e}")
            raise

        self.batch_data = None
        self.nav_buttons = {}
        self.active_nav = None

        self._setup_design_system()
        self._build_layout()
        self.load_dashboard()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    # ---------------- UI helpers ----------------
    def _soft_color(self, color, blend_to_white=0.85):
        """Return lighter 6-digit hex (Tkinter doesn't support #RRGGBBAA)."""
        try:
            c = str(color).strip().lstrip("#")
            if len(c) == 3:
                c = "".join(ch * 2 for ch in c)
            if len(c) == 8:
                c = c[:6]
            if len(c) != 6:
                return color
            r = int(c[0:2], 16)
            g = int(c[2:4], 16)
            b = int(c[4:6], 16)
            r = int(r + (255 - r) * blend_to_white)
            g = int(g + (255 - g) * blend_to_white)
            b = int(b + (255 - b) * blend_to_white)
            return f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            return color

    def _setup_design_system(self):
        self.surface = self._soft_color(self.colors["dark"], 0.93)
        self.surface_alt = self._soft_color(self.colors["dark"], 0.97)
        self.title_color = self.colors["primary"]

        self.style.configure(".", font=("Segoe UI", 10))
        self.style.configure("App.TFrame", background=self.colors["bg"])
        self.style.configure("Panel.TFrame", background=self.surface, relief="flat")
        self.style.configure("Sidebar.TFrame", background=self.colors["dark"])
        self.style.configure("SidebarHeader.TFrame", background=self.colors["dark"])
        self.style.configure("Topbar.TFrame", background=self.surface_alt)
        self.style.configure("Status.TFrame", background=self.surface_alt)

        self.style.configure(
            "Brand.TLabel",
            background=self.colors["dark"],
            foreground="white",
            font=("Segoe UI Semibold", 18),
        )
        self.style.configure(
            "BrandSub.TLabel",
            background=self.colors["dark"],
            foreground=self._soft_color(self.colors["light"], 0.15),
            font=("Segoe UI", 9),
        )
        self.style.configure(
            "Title.TLabel",
            background=self.surface_alt,
            foreground=self.title_color,
            font=("Segoe UI Semibold", 24),
        )
        self.style.configure(
            "Subtitle.TLabel",
            background=self.surface_alt,
            foreground=self.colors["secondary"],
            font=("Segoe UI", 10),
        )
        self.style.configure("SectionTitle.TLabel", foreground=self.title_color, font=("Segoe UI Semibold", 12))
        self.style.configure("Muted.TLabel", foreground=self.colors["secondary"], font=("Segoe UI", 9))

        self.style.configure("Nav.TButton", font=("Segoe UI Semibold", 10), padding=(14, 10), anchor="w")
        self.style.configure("ActionPrimary.TButton", font=("Segoe UI Semibold", 10), padding=(14, 10))
        self.style.configure("ActionSecondary.TButton", font=("Segoe UI Semibold", 10), padding=(12, 10))
        self.style.configure("ActionGhost.TButton", font=("Segoe UI", 10), padding=(10, 9))

        self.style.configure("Modern.Treeview", rowheight=30, borderwidth=0, font=("Segoe UI", 10))
        self.style.configure("Modern.Treeview.Heading", font=("Segoe UI Semibold", 10))

    def _tip(self, widget, text: str):
        if ToolTip is None:
            return
        try:
            ToolTip(widget, text=text, bootstyle=(INFO, INVERSE))
        except Exception:
            try:
                ToolTip(widget, text=text)
            except Exception:
                pass

    def _build_layout(self):
        # Sidebar
        self.sidebar = ttk.Frame(self.root, width=260, style="Sidebar.TFrame")
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        header = ttk.Frame(self.sidebar, style="SidebarHeader.TFrame")
        header.pack(fill=tk.X, pady=(18, 16))

        # Logo (FIX: crop vùng trong suốt, giữ tỉ lệ, canh giữa, hiển thị đẹp hơn)
        LOGO_SIZE = 96
        logo = tk.Canvas(header, width=LOGO_SIZE, height=LOGO_SIZE,
                         bg=self.colors["dark"], highlightthickness=0)
        logo.pack()

        try:
            from PIL import Image, ImageTk, ImageOps, ImageDraw

            # Ưu tiên file bạn đang dùng trước để tránh lỡ lấy nhầm logo nền trắng
            logo_candidates = [
                rpath("LOGO FONT BLACK.png"),
                rpath("LOGO FONT BLACK.PNG"),
                rpath("logo.png"),
                rpath("logo.jpg"),
                rpath("logo.jpeg"),
            ]
            logo_path = next((p for p in logo_candidates if os.path.exists(p)), None)
            if logo_path is None:
                raise FileNotFoundError("Logo not found")

            im = Image.open(logo_path).convert("RGBA")
            im = ImageOps.exif_transpose(im)

            # 1) Crop theo vùng content thật (loại bỏ vùng trong suốt dư)
            bbox = im.getbbox()
            if bbox:
                im = im.crop(bbox)

            # 2) Giữ tỉ lệ + fit vào khung (không méo)
            inner = LOGO_SIZE - 18
            im = ImageOps.contain(im, (inner, inner), Image.LANCZOS)

            # 3) Tạo badge bo góc (không cắt logo như mask tròn)
            badge = Image.new("RGBA", (LOGO_SIZE, LOGO_SIZE), (0, 0, 0, 0))
            d = ImageDraw.Draw(badge)
            d.rounded_rectangle(
                (1, 1, LOGO_SIZE - 2, LOGO_SIZE - 2),
                radius=22,
                fill=(255, 255, 255, 28),
                outline=(255, 255, 255, 70),
                width=2,
            )

            # 4) Dán logo vào giữa
            x = (LOGO_SIZE - im.width) // 2
            y = (LOGO_SIZE - im.height) // 2
            badge.alpha_composite(im, (x, y))

            self.logo_img = ImageTk.PhotoImage(badge)
            logo.create_image(LOGO_SIZE // 2, LOGO_SIZE // 2, image=self.logo_img)

        except Exception:
            # fallback nếu không load được ảnh
            logo.create_oval(8, 8, LOGO_SIZE - 8, LOGO_SIZE - 8,
                             fill=self.colors["primary"], outline="")
            logo.create_text(LOGO_SIZE // 2, LOGO_SIZE // 2,
                             text="AI", fill="white", font=("Segoe UI Semibold", 18))


        ttk.Label(header, text="ChurnPredict", style="Brand.TLabel").pack(pady=(10, 0))
        ttk.Label(header, text="Customer Retention Studio", style="BrandSub.TLabel").pack()

        nav = ttk.Frame(self.sidebar, style="Sidebar.TFrame")
        nav.pack(fill=tk.X, padx=14, pady=(6, 12))

        items = [
            ("dashboard", "Dashboard", "🏠", self.load_dashboard),
            ("single", "Dự đoán đơn lẻ", "🔍", self.show_prediction_form),
            ("batch", "Dự đoán hàng loạt", "📁", self.show_batch_prediction),
            ("history", "Lịch sử", "📋", self.show_history),
            ("about", "Giới thiệu", "ℹ️", self.show_about),
        ]
        for key, label, icon, cmd in items:
            btn = ttk.Button(nav, text=f"{icon}  {label}", command=cmd,
                             style="Nav.TButton", bootstyle=(SECONDARY, OUTLINE))
            btn.pack(fill=tk.X, pady=4)
            self._tip(btn, label)
            self.nav_buttons[key] = btn

        bottom = ttk.Frame(self.sidebar, style="Sidebar.TFrame")
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=14)
        ttk.Separator(bottom).pack(fill=tk.X, pady=(0, 8))
        ttk.Label(bottom, text="Version 2.2", style="BrandSub.TLabel").pack(anchor="w")
        ttk.Label(bottom, text=f"Theme: {self.style.theme.name}", style="BrandSub.TLabel").pack(anchor="w")

        # Topbar
        self.header = ttk.Frame(self.root, style="Topbar.TFrame", padding=(20, 14))
        self.header.pack(side=tk.TOP, fill=tk.X, padx=(16, 20), pady=(16, 0))

        left = ttk.Frame(self.header, style="Topbar.TFrame")
        left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.title_label = ttk.Label(left, text="Dashboard", style="Title.TLabel")
        self.title_label.pack(anchor="w")
        self.subtitle_label = ttk.Label(left, text="Customer Retention Intelligence", style="Subtitle.TLabel")
        self.subtitle_label.pack(anchor="w")

        right = ttk.Frame(self.header, style="Topbar.TFrame")
        right.pack(side=tk.RIGHT)
        self.time_label = ttk.Label(right, text="", style="Subtitle.TLabel")
        self.time_label.pack(side=tk.RIGHT, padx=(12, 0))

        refresh_btn = ttk.Button(right, text="↻ Làm mới", command=self.refresh,
                                 style="ActionGhost.TButton", bootstyle=(INFO, OUTLINE))
        refresh_btn.pack(side=tk.RIGHT)
        self._tip(refresh_btn, "Làm mới dữ liệu")

        # Content
        self.content_outer = ttk.Frame(self.root, style="App.TFrame")
        self.content_outer.pack(fill=tk.BOTH, expand=True, padx=(16, 20), pady=(12, 8))
        self.content_frame = ttk.Frame(self.content_outer, style="Panel.TFrame", padding=18)
        self.content_frame.pack(fill=tk.BOTH, expand=True)

        # Status
        self.status_bar = ttk.Frame(self.root, style="Status.TFrame", padding=(14, 8))
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=(16, 20), pady=(0, 14))
        self.status_label = ttk.Label(self.status_bar, text="Ready", style="Muted.TLabel")
        self.status_label.pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(self.status_bar, mode="indeterminate", length=220, bootstyle=STRIPED)

        self._update_time()

    def _update_time(self):
        try:
            if not self.root.winfo_exists():
                return
            self.time_label.config(text=datetime.now().strftime("%d/%m/%Y  %H:%M"))
            self.root.after(30000, self._update_time)
        except tk.TclError:
            return

    def _set_active_nav(self, key):
        self.active_nav = key
        for k, btn in self.nav_buttons.items():
            btn.configure(bootstyle=(PRIMARY,) if k == key else (SECONDARY, OUTLINE))

    def clear_content(self):
        for w in self.content_frame.winfo_children():
            w.destroy()

    def set_title(self, title, subtitle=""):
        self.title_label.config(text=title)
        self.subtitle_label.config(text=subtitle if subtitle else "Customer Retention Intelligence")

    def update_status(self, message):
        self.status_label.config(text=message)
        self.root.update_idletasks()

    def show_progress(self):
        self.progress.pack(side=tk.RIGHT, padx=10)
        self.progress.start(12)

    def hide_progress(self):
        self.progress.stop()
        self.progress.pack_forget()

    def refresh(self):
        t = (self.title_label.cget("text") or "").lower()
        if "dashboard" in t:
            self.load_dashboard()
        elif "đơn lẻ" in t or "single" in t:
            self.show_prediction_form()
        elif "hàng loạt" in t or "batch" in t:
            self.show_batch_prediction()
        elif "lịch sử" in t or "history" in t:
            self.show_history()
        else:
            self.load_dashboard()

    def _kpi_card(self, parent, col, title, value, icon, color):
        card = ttk.Frame(parent, style="Panel.TFrame", padding=14)
        card.grid(row=0, column=col, padx=8, pady=8, sticky="nsew")
        parent.columnconfigure(col, weight=1)

        top = ttk.Frame(card, style="Panel.TFrame")
        top.pack(fill=tk.X)
        ttk.Label(top, text=icon, font=("Segoe UI Emoji", 20), background=self.surface).pack(side=tk.LEFT)
        ttk.Label(top, text=title, style="Muted.TLabel").pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(card, text=value, font=("Segoe UI Semibold", 20),
                  foreground=color, background=self.surface).pack(anchor="w", pady=(8, 0))

    # ==================== DASHBOARD ====================
    def load_dashboard(self):
        self._set_active_nav("dashboard")
        self.clear_content()
        self.set_title("Dashboard", "Tổng quan churn và hành động nhanh")
        self.update_status("Đang tải dữ liệu...")
        self.show_progress()

        stats = self.db.get_statistics()

        hero = ttk.Frame(self.content_frame, style="Panel.TFrame")
        hero.pack(fill=tk.X, pady=(0, 10))

        hero_left = ttk.Frame(hero, style="Panel.TFrame")
        hero_left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(hero_left, text="Retention Command Center", style="SectionTitle.TLabel").pack(anchor="w")
        ttk.Label(
            hero_left,
            text="Theo dõi rủi ro rời bỏ & kích hoạt hành động giữ chân khách hàng theo thời gian thực.",
            style="Muted.TLabel",
            wraplength=640,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(4, 0))

        hero_right = ttk.Frame(hero, style="Panel.TFrame")
        hero_right.pack(side=tk.RIGHT)
        ttk.Button(hero_right, text="Dự đoán đơn lẻ", command=self.show_prediction_form,
                   bootstyle=SUCCESS, style="ActionPrimary.TButton").pack(side=tk.LEFT, padx=5)
        ttk.Button(hero_right, text="Dự đoán hàng loạt", command=self.show_batch_prediction,
                   bootstyle=INFO, style="ActionSecondary.TButton").pack(side=tk.LEFT, padx=5)
        ttk.Button(hero_right, text="Lịch sử", command=self.show_history,
                   bootstyle=(SECONDARY, OUTLINE), style="ActionGhost.TButton").pack(side=tk.LEFT, padx=5)

        row = ttk.Frame(self.content_frame, style="Panel.TFrame")
        row.pack(fill=tk.X, pady=(6, 6))

        kpis = ttk.Frame(row, style="Panel.TFrame")
        kpis.pack(side=tk.LEFT, fill=tk.X, expand=True)

        stats_data = [
            ("Tổng dự đoán", str(stats["total_predictions"]), "📊", self.colors["info"]),
            ("Tỷ lệ rời bỏ", f'{stats["churn_rate"]:.1%}', "⚠️", self.colors["warning"]),
            ("Nguy cơ cao", str(stats["high_risk"]), "🔴", self.colors["danger"]),
            ("Doanh thu rủi ro", f'${stats["revenue_risk"]:,.0f}', "💰", self.colors["success"]),
        ]
        for i, (title, value, icon, color) in enumerate(stats_data):
            self._kpi_card(kpis, i, title, value, icon, color)

        churn_pct = int(round(stats["churn_rate"] * 100))
        meter_wrap = ttk.Frame(row, style="Panel.TFrame", padding=10)
        meter_wrap.pack(side=tk.RIGHT, padx=(10, 0))
        ttk.Label(meter_wrap, text="Churn Rate", style="Muted.TLabel").pack(anchor="w")

        if Meter is not None:
            meter_style = "success" if churn_pct < 30 else ("warning" if churn_pct < 60 else "danger")
            try:
                m = Meter(
                    meter_wrap,
                    metersize=160,
                    padding=8,
                    amounttotal=100,
                    amountused=churn_pct,
                    textright="%",
                    bootstyle=meter_style,
                )
                m.pack()
            except Exception:
                ttk.Label(meter_wrap, text=f"{churn_pct}%", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        else:
            ttk.Label(meter_wrap, text=f"{churn_pct}%", font=("Segoe UI", 20, "bold")).pack(anchor="w")

        recent_frame = ttk.LabelFrame(self.content_frame, text="Dự đoán gần đây", padding=14)
        recent_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self._create_recent_table(recent_frame)

        self.hide_progress()
        self.update_status("Dashboard sẵn sàng")

    def _create_recent_table(self, parent):
        history = self.db.get_recent_predictions(20)
        if not history:
            ttk.Label(parent, text="Chưa có dữ liệu dự đoán", style="Muted.TLabel").pack(pady=20)
            return

        columns = ("Thời gian", "Mức rủi ro", "Dự đoán", "Xác suất", "Hợp đồng")
        tree = ttk.Treeview(parent, columns=columns, show="headings", height=10, style="Modern.Treeview")

        widths = [170, 130, 110, 110, 170]
        for c, w in zip(columns, widths):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center")

        sb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)

        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        for pred in history:
            risk = pred["risk_level"]
            tag = "success" if risk == "Low Risk" else ("warning" if risk == "Medium Risk" else "danger")
            tree.insert(
                "",
                "end",
                values=(
                    str(pred["timestamp"])[:16],
                    pred["risk_level"],
                    pred["prediction"],
                    f'{float(pred["probability"]):.1%}',
                    pred.get("contract", ""),
                ),
                tags=(tag,),
            )

        tree.tag_configure("danger", background=self._soft_color(self.colors["danger"]))
        tree.tag_configure("warning", background=self._soft_color(self.colors["warning"]))
        tree.tag_configure("success", background=self._soft_color(self.colors["success"]))

    # ==================== SINGLE PREDICTION ====================
    def show_prediction_form(self):
        self._set_active_nav("single")
        self.clear_content()
        self.set_title("Dự đoán đơn lẻ", "Nhập thông tin để chấm điểm churn tức thì")

        self.gender_var = tk.StringVar(value="Male")
        self.senior_var = tk.StringVar(value="No")
        self.partner_var = tk.StringVar(value="No")
        self.dependents_var = tk.StringVar(value="No")
        self.tenure_var = tk.IntVar(value=12)

        self.phone_var = tk.StringVar(value="Yes")
        self.multiple_lines_var = tk.StringVar(value="No")
        self.internet_var = tk.StringVar(value="DSL")

        self.contract_var = tk.StringVar(value="Month-to-month")
        self.paperless_var = tk.StringVar(value="Yes")
        self.payment_var = tk.StringVar(value="Electronic check")
        self.monthly_var = tk.DoubleVar(value=65.5)
        self.total_var = tk.DoubleVar(value=786.0)

        self.online_security_var = tk.StringVar(value="No")
        self.online_backup_var = tk.StringVar(value="No")
        self.device_protection_var = tk.StringVar(value="No")
        self.tech_support_var = tk.StringVar(value="No")
        self.streaming_tv_var = tk.StringVar(value="No")
        self.streaming_movies_var = tk.StringVar(value="No")

        form = ttk.Frame(self.content_frame, style="Panel.TFrame")
        form.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(form, text="👤 Thông tin khách hàng", padding=16)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        right = ttk.Frame(form, style="Panel.TFrame")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        acc = ttk.LabelFrame(right, text="💳 Thông tin tài khoản", padding=16)
        acc.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        svc = ttk.LabelFrame(right, text="📡 Dịch vụ", padding=16)
        svc.pack(fill=tk.BOTH, expand=True)

        r = 0
        ttk.Label(left, text="Giới tính:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="Nam", variable=self.gender_var, value="Male", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Nữ", variable=self.gender_var, value="Female", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        r += 1

        ttk.Label(left, text="Người cao tuổi:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="Có", variable=self.senior_var, value="Yes", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Không", variable=self.senior_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        r += 1

        ttk.Label(left, text="Có đối tác:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="Có", variable=self.partner_var, value="Yes", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Không", variable=self.partner_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        r += 1

        ttk.Label(left, text="Người phụ thuộc:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="Có", variable=self.dependents_var, value="Yes", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Không", variable=self.dependents_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        r += 1

        ttk.Label(left, text="Thời gian SD (tháng):").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Spinbox(left, from_=0, to=100, textvariable=self.tenure_var, width=10).grid(row=r, column=1, sticky="w", padx=4)
        r += 1

        ttk.Label(left, text="Dịch vụ điện thoại:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="Có", variable=self.phone_var, value="Yes", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Không", variable=self.phone_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        r += 1

        ttk.Label(left, text="Nhiều đường dây:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="Có", variable=self.multiple_lines_var, value="Yes", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Không", variable=self.multiple_lines_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        ttk.Radiobutton(left, text="Không có ĐT", variable=self.multiple_lines_var, value="No phone service", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=3, padx=4)
        r += 1

        ttk.Label(left, text="Internet:").grid(row=r, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(left, text="DSL", variable=self.internet_var, value="DSL", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=1, padx=4)
        ttk.Radiobutton(left, text="Cáp quang", variable=self.internet_var, value="Fiber optic", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=2, padx=4)
        ttk.Radiobutton(left, text="Không", variable=self.internet_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=r, column=3, padx=4)

        rr = 0
        ttk.Label(acc, text="Hợp đồng:").grid(row=rr, column=0, sticky="e", padx=6, pady=8)
        ttk.Combobox(acc, textvariable=self.contract_var,
                     values=("Month-to-month", "One year", "Two year"),
                     state="readonly", width=25).grid(row=rr, column=1, sticky="w", padx=4)
        rr += 1

        ttk.Label(acc, text="Hóa đơn điện tử:").grid(row=rr, column=0, sticky="e", padx=6, pady=8)
        ttk.Radiobutton(acc, text="Có", variable=self.paperless_var, value="Yes", bootstyle=(PRIMARY, "toolbutton")).grid(row=rr, column=1, padx=4)
        ttk.Radiobutton(acc, text="Không", variable=self.paperless_var, value="No", bootstyle=(PRIMARY, "toolbutton")).grid(row=rr, column=2, padx=4)
        rr += 1

        ttk.Label(acc, text="Thanh toán:").grid(row=rr, column=0, sticky="e", padx=6, pady=8)
        ttk.Combobox(
            acc,
            textvariable=self.payment_var,
            values=("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"),
            state="readonly",
            width=35,
        ).grid(row=rr, column=1, columnspan=3, sticky="w", padx=4)
        rr += 1

        ttk.Label(acc, text="Cước tháng ($):").grid(row=rr, column=0, sticky="e", padx=6, pady=8)
        ttk.Spinbox(acc, from_=0, to=200, increment=0.5, textvariable=self.monthly_var, width=10).grid(row=rr, column=1, sticky="w", padx=4)
        rr += 1

        ttk.Label(acc, text="Tổng cước ($):").grid(row=rr, column=0, sticky="e", padx=6, pady=8)
        ttk.Label(acc, textvariable=self.total_var, font=("Segoe UI", 12, "bold"), foreground=self.colors["primary"]).grid(row=rr, column=1, sticky="w", padx=4)

        def update_total(*_):
            self.total_var.set(float(self.tenure_var.get()) * float(self.monthly_var.get()))

        self.tenure_var.trace_add("write", update_total)
        self.monthly_var.trace_add("write", update_total)
        update_total()

        services = [
            ("Bảo mật", self.online_security_var),
            ("Sao lưu", self.online_backup_var),
            ("Bảo vệ", self.device_protection_var),
            ("Hỗ trợ KT", self.tech_support_var),
            ("TV trực tuyến", self.streaming_tv_var),
            ("Phim trực tuyến", self.streaming_movies_var),
        ]
        sr = 0
        for label, var in services:
            ttk.Label(svc, text=f"{label}:").grid(row=sr, column=0, sticky="e", padx=6, pady=6)
            ttk.Radiobutton(svc, text="Có", variable=var, value="Yes", bootstyle=(SUCCESS, "toolbutton")).grid(row=sr, column=1, padx=4)
            ttk.Radiobutton(svc, text="Không", variable=var, value="No", bootstyle=(SECONDARY, "toolbutton")).grid(row=sr, column=2, padx=4)
            sr += 1

        btns = ttk.Frame(self.content_frame, style="Panel.TFrame")
        btns.pack(fill=tk.X, pady=14)

        predict_btn = ttk.Button(btns, text="🔮 Dự đoán ngay", command=self.predict_single, bootstyle=SUCCESS, style="ActionPrimary.TButton")
        predict_btn.pack(side=tk.LEFT, padx=6)
        self._tip(predict_btn, "Thực hiện dự đoán churn")

        clear_btn = ttk.Button(btns, text="🧹 Xóa form", command=self.clear_form, bootstyle=SECONDARY, style="ActionSecondary.TButton")
        clear_btn.pack(side=tk.LEFT, padx=6)

        back_btn = ttk.Button(btns, text="⬅️ Dashboard", command=self.load_dashboard, bootstyle=(SECONDARY, OUTLINE), style="ActionGhost.TButton")
        back_btn.pack(side=tk.RIGHT, padx=6)

    def clear_form(self):
        try:
            self.gender_var.set("Male")
            self.senior_var.set("No")
            self.partner_var.set("No")
            self.dependents_var.set("No")
            self.tenure_var.set(12)
            self.phone_var.set("Yes")
            self.multiple_lines_var.set("No")
            self.internet_var.set("DSL")
            self.contract_var.set("Month-to-month")
            self.paperless_var.set("Yes")
            self.payment_var.set("Electronic check")
            self.monthly_var.set(65.5)
            self.online_security_var.set("No")
            self.online_backup_var.set("No")
            self.device_protection_var.set("No")
            self.tech_support_var.set("No")
            self.streaming_tv_var.set("No")
            self.streaming_movies_var.set("No")
            self.update_status("Đã xóa form")
        except Exception:
            pass

    def predict_single(self):
        try:
            self.show_progress()
            self.update_status("Đang dự đoán...")

            customer_data = {
                "gender": self.gender_var.get(),
                "SeniorCitizen": 1 if self.senior_var.get() == "Yes" else 0,
                "Partner": self.partner_var.get(),
                "Dependents": self.dependents_var.get(),
                "tenure": int(self.tenure_var.get()),
                "PhoneService": self.phone_var.get(),
                "MultipleLines": self.multiple_lines_var.get(),
                "InternetService": self.internet_var.get(),
                "OnlineSecurity": self.online_security_var.get(),
                "OnlineBackup": self.online_backup_var.get(),
                "DeviceProtection": self.device_protection_var.get(),
                "TechSupport": self.tech_support_var.get(),
                "StreamingTV": self.streaming_tv_var.get(),
                "StreamingMovies": self.streaming_movies_var.get(),
                "Contract": self.contract_var.get(),
                "PaperlessBilling": self.paperless_var.get(),
                "PaymentMethod": self.payment_var.get(),
                "MonthlyCharges": float(self.monthly_var.get()),
                "TotalCharges": float(self.total_var.get()),
            }

            result = self.predictor.predict(customer_data)

            if result.get("_error"):
                self.update_status("⚠️ Predict lỗi (xem popup Debug)")
            else:
                self.update_status("Dự đoán thành công!")

            self.db.save_prediction(result)

            self.hide_progress()
            self.show_prediction_result(result)

        except Exception as e:
            self.hide_progress()
            messagebox.showerror("Lỗi", f"Dự đoán thất bại: {e}")

    def show_prediction_result(self, result: dict):
        win = tk.Toplevel(self.root)
        win.title("Kết quả dự đoán")
        win.geometry("650x640")
        win.configure(bg=self.colors["bg"])
        win.transient(self.root)
        win.grab_set()

        risk_colors = {
            "High Risk": self.colors["danger"],
            "Medium Risk": self.colors["warning"],
            "Low Risk": self.colors["success"],
        }
        header_color = risk_colors.get(result["risk_level"], self.colors["primary"])
        emoji = {"High Risk": "🔴", "Medium Risk": "🟠", "Low Risk": "🟢"}.get(result["risk_level"], "⚪")

        header = tk.Frame(win, bg=header_color, height=100)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(header, text=f"{emoji}  {result['risk_level']}  {emoji}",
                 font=("Segoe UI", 24, "bold"), bg=header_color, fg="white").pack(expand=True)

        body = ttk.Frame(win, padding=18)
        body.pack(fill=tk.BOTH, expand=True)

        box = ttk.LabelFrame(body, text="📊 Kết quả", padding=16)
        box.pack(fill=tk.X, pady=(0, 12))

        prob = float(result["probability"])
        prob_color = self.colors["danger"] if prob >= 0.5 else self.colors["success"]

        ttk.Label(box, text="Xác suất rời bỏ:", font=("Segoe UI", 12)).pack(anchor="w")
        ttk.Label(box, text=f"{prob:.1%}", font=("Segoe UI", 20, "bold"),
                  foreground=prob_color).pack(anchor="w", pady=(2, 8))

        pred_text = "RỜI BỎ" if result["prediction"] == "Churn" else "Ở LẠI"
        pred_color = self.colors["danger"] if result["prediction"] == "Churn" else self.colors["success"]

        ttk.Label(box, text="Dự đoán:", font=("Segoe UI", 12)).pack(anchor="w")
        ttk.Label(box, text=pred_text, font=("Segoe UI", 16, "bold"),
                  foreground=pred_color).pack(anchor="w", pady=(2, 6))

        info = (
            f"• Thời gian SD: {result['tenure']} tháng\n"
            f"• Hợp đồng: {result['contract']}\n"
            f"• Cước tháng: ${result['monthly_charges']:.2f}"
        )
        ttk.Label(box, text=info, justify=tk.LEFT).pack(anchor="w", pady=(6, 0))

        rec = ttk.LabelFrame(body, text="💡 Gợi ý giữ chân", padding=12)
        rec.pack(fill=tk.BOTH, expand=True)
        for r in result["recommendations"]:
            ttk.Label(rec, text=f"  {r}", wraplength=560, justify=tk.LEFT).pack(anchor="w", pady=3)

        if result.get("_error"):
            warn = ttk.LabelFrame(body, text="⚠️ Debug", padding=10)
            warn.pack(fill=tk.X, pady=(10, 0))
            ttk.Label(warn, text=str(result["_error"]), wraplength=560, justify=tk.LEFT).pack(anchor="w")

        btns = ttk.Frame(win, padding=14)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="➕ Dự đoán mới",
                   command=lambda: (win.destroy(), self.show_prediction_form()),
                   bootstyle=SUCCESS, style="ActionPrimary.TButton").pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="Đóng",
                   command=win.destroy,
                   bootstyle=SECONDARY, style="ActionSecondary.TButton").pack(side=tk.RIGHT, padx=6)

    # ==================== BATCH ====================
    def show_batch_prediction(self):
        self._set_active_nav("batch")
        self.clear_content()
        self.set_title("Dự đoán hàng loạt", "Nhập CSV và xử lý churn theo lô")

        guide = ttk.LabelFrame(self.content_frame, text="📘 Hướng dẫn", padding=12)
        guide.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(
            guide,
            text="1) Chuẩn bị file CSV Telco (có các cột Telco)\n2) Import CSV\n3) Chạy dự đoán\n4) Kết quả lưu SQLite + hiển thị thống kê",
            justify=tk.LEFT,
        ).pack(anchor="w")

        btns = ttk.Frame(self.content_frame, style="Panel.TFrame")
        btns.pack(fill=tk.X, pady=10)

        b1 = ttk.Button(btns, text="📂 Import CSV", command=self.import_csv_batch, bootstyle=PRIMARY, style="ActionSecondary.TButton")
        b1.pack(side=tk.LEFT, padx=6)
        self._tip(b1, "Chọn file CSV để dự đoán")

        b2 = ttk.Button(btns, text="🚀 Chạy dự đoán", command=self.run_batch_prediction, bootstyle=SUCCESS, style="ActionPrimary.TButton")
        b2.pack(side=tk.LEFT, padx=6)

        b3 = ttk.Button(btns, text="⬅️ Dashboard", command=self.load_dashboard, bootstyle=(SECONDARY, OUTLINE), style="ActionGhost.TButton")
        b3.pack(side=tk.RIGHT, padx=6)

        self.batch_frame = ttk.LabelFrame(self.content_frame, text="📊 Kết quả", padding=12)
        self.batch_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        ttk.Label(self.batch_frame, text="Chưa có dữ liệu. Hãy Import CSV trước.", style="Muted.TLabel").pack(pady=30)

    def import_csv_batch(self):
        path = filedialog.askopenfilename(title="Chọn file CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
            # If file includes customerID/Churn, remove them safely
            if "customerID" in df.columns:
                df = df.drop(columns=["customerID"])
            if "Churn" in df.columns:
                df = df.drop(columns=["Churn"])
            df = self.processor.clean_input_df(df)
            self.batch_data = df

            for w in self.batch_frame.winfo_children():
                w.destroy()

            ttk.Label(self.batch_frame, text=f"📄 {os.path.basename(path)}", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
            preview = scrolledtext.ScrolledText(self.batch_frame, height=12, font=("Consolas", 9))
            preview.pack(fill=tk.BOTH, expand=True)
            preview.insert(tk.INSERT, df.head(12).to_string(index=False))
            preview.config(state=tk.DISABLED)

            self.update_status(f"Đã tải {len(df)} dòng dữ liệu")
            messagebox.showinfo("Thành công", f"Đã tải {len(df)} khách hàng")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể đọc file: {e}")

    def run_batch_prediction(self):
        if self.batch_data is None or not isinstance(self.batch_data, pd.DataFrame):
            messagebox.showwarning("Cảnh báo", "Vui lòng Import CSV trước!")
            return
        try:
            self.show_progress()
            self.update_status("Đang chạy dự đoán hàng loạt...")

            results = []
            df = self.batch_data.copy()

            for _, row in df.iterrows():
                customer_data = row.to_dict()
                res = self.predictor.predict(customer_data)
                results.append(res)
                self.db.save_prediction(res)

            self.hide_progress()
            self.update_status(f"Đã dự đoán {len(results)} khách hàng")
            messagebox.showinfo("Thành công", f"Đã dự đoán {len(results)} khách hàng!")
            self._show_batch_summary(results)

        except Exception as e:
            self.hide_progress()
            messagebox.showerror("Lỗi", f"Dự đoán thất bại: {e}")

    def _show_batch_summary(self, results):
        for w in self.batch_frame.winfo_children():
            w.destroy()

        df = pd.DataFrame(results)
        total = len(df)
        churn = int((df["prediction"] == "Churn").sum())
        high_risk = int((df["risk_level"] == "High Risk").sum())
        revenue = float(df.loc[df["prediction"] == "Churn", "monthly_charges"].sum())

        kpis = ttk.Frame(self.batch_frame, style="Panel.TFrame")
        kpis.pack(fill=tk.X, pady=(0, 12))

        items = [
            ("Tổng KH", f"{total}", "👥", self.colors["info"]),
            ("Rời bỏ", f"{churn} ({(churn/total if total else 0):.1%})", "⚠️", self.colors["danger"]),
            ("Nguy cơ cao", f"{high_risk} ({(high_risk/total if total else 0):.1%})", "🔥", self.colors["warning"]),
            ("Doanh thu rủi ro", f"${revenue:,.0f}", "💸", self.colors["success"]),
        ]
        for i, (t, v, icon, col) in enumerate(items):
            self._kpi_card(kpis, i, t, v, icon, col)

        ttk.Label(self.batch_frame, text="📋 Chi tiết (50 dòng đầu)", style="SectionTitle.TLabel").pack(anchor="w", pady=(6, 6))

        table = ttk.Frame(self.batch_frame, style="Panel.TFrame")
        table.pack(fill=tk.BOTH, expand=True)

        cols = ("STT", "Thời gian", "Xác suất", "Mức rủi ro", "Dự đoán")
        tree = ttk.Treeview(table, columns=cols, show="headings", height=14, style="Modern.Treeview")

        widths = [60, 170, 110, 140, 120]
        for c, w in zip(cols, widths):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center")

        sb = ttk.Scrollbar(table, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        for i, r in enumerate(results[:50], 1):
            risk = r["risk_level"]
            tag = "success" if risk == "Low Risk" else ("warning" if risk == "Medium Risk" else "danger")
            tree.insert("", "end", values=(i, r["timestamp"][:16], f"{float(r['probability']):.1%}", risk, r["prediction"]), tags=(tag,))

        tree.tag_configure("danger", background=self._soft_color(self.colors["danger"]))
        tree.tag_configure("warning", background=self._soft_color(self.colors["warning"]))
        tree.tag_configure("success", background=self._soft_color(self.colors["success"]))

    # ==================== HISTORY ====================
    def show_history(self):
        self._set_active_nav("history")
        self.clear_content()
        self.set_title("Lịch sử dự đoán", "Theo dõi churn theo thời gian")

        history = self.db.get_recent_predictions(200)
        if not history:
            ttk.Label(self.content_frame, text="📭 Chưa có dữ liệu dự đoán nào!", style="Muted.TLabel").pack(pady=50)
            return

        df = pd.DataFrame(history)
        total = len(df)
        churn = int((df["prediction"] == "Churn").sum())
        high_risk = int((df["risk_level"] == "High Risk").sum())
        avg_prob = float(df["probability"].mean())

        kpis = ttk.Frame(self.content_frame, style="Panel.TFrame")
        kpis.pack(fill=tk.X, pady=(0, 12))

        items = [
            ("Tổng dự đoán", f"{total}", "📈", self.colors["info"]),
            ("Rời bỏ", f"{churn} ({(churn/total if total else 0):.1%})", "🚨", self.colors["danger"]),
            ("Nguy cơ cao", f"{high_risk} ({(high_risk/total if total else 0):.1%})", "🔴", self.colors["warning"]),
            ("Xác suất TB", f"{avg_prob:.1%}", "🧠", self.colors["success"]),
        ]
        for i, (t, v, icon, col) in enumerate(items):
            self._kpi_card(kpis, i, t, v, icon, col)

        table = ttk.Frame(self.content_frame, style="Panel.TFrame")
        table.pack(fill=tk.BOTH, expand=True)

        cols = ("Thời gian", "Mức rủi ro", "Dự đoán", "Xác suất", "Tháng SD", "Hợp đồng")
        tree = ttk.Treeview(table, columns=cols, show="headings", height=18, style="Modern.Treeview")

        widths = [170, 130, 110, 110, 110, 170]
        for c, w in zip(cols, widths):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center")

        sb = ttk.Scrollbar(table, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        for r in history:
            risk = r["risk_level"]
            tag = "success" if risk == "Low Risk" else ("warning" if risk == "Medium Risk" else "danger")
            tree.insert(
                "",
                "end",
                values=(
                    str(r["timestamp"])[:16],
                    r["risk_level"],
                    r["prediction"],
                    f"{float(r['probability']):.1%}",
                    r.get("tenure", 0),
                    r.get("contract", ""),
                ),
                tags=(tag,),
            )

        tree.tag_configure("danger", background=self._soft_color(self.colors["danger"]))
        tree.tag_configure("warning", background=self._soft_color(self.colors["warning"]))
        tree.tag_configure("success", background=self._soft_color(self.colors["success"]))

        ttk.Button(self.content_frame, text="⬅️ Dashboard", command=self.load_dashboard,
                   bootstyle=(SECONDARY, OUTLINE), style="ActionGhost.TButton").pack(pady=14)

    # ==================== ABOUT ====================
    def show_about(self):
        self._set_active_nav("about")
        win = tk.Toplevel(self.root)
        win.title("Giới thiệu")
        win.geometry("520x560")
        win.configure(bg=self.colors["bg"])
        win.transient(self.root)
        win.grab_set()

        canvas = tk.Canvas(win, width=110, height=110, bg=self.colors["bg"], highlightthickness=0)
        canvas.create_oval(10, 10, 100, 100, fill=self.colors["primary"], outline="")
        canvas.create_text(55, 55, text="📊", fill="white", font=("Segoe UI", 46))
        canvas.pack(pady=(24, 10))

        ttk.Label(win, text="Telco Customer Churn Prediction", font=("Segoe UI", 16, "bold")).pack()
        ttk.Label(win, text="Phiên bản 2.2", foreground=self.colors["secondary"]).pack(pady=(4, 14))

        model_name = os.path.basename(self.predictor.model_path) if self.predictor.model_path else "N/A"
        text = (
            "🎯 Ứng dụng dự đoán churn cho khách hàng viễn thông.\n\n"
            "✨ Tính năng:\n"
            "  • Dự đoán đơn lẻ (form)\n"
            "  • Dự đoán hàng loạt từ CSV\n"
            "  • Dashboard KPI + Meter\n"
            "  • Lịch sử dự đoán (SQLite)\n\n"
            "🛠️ Tech: Python + Tkinter + ttkbootstrap + scikit-learn\n"
            f"\n📁 Folder: {BASE_DIR}\n"
            f"🧠 Model: {model_name}\n"
        )
        ttk.Label(win, text=text, justify=tk.LEFT, wraplength=480).pack(padx=20, pady=10, anchor="w")
        ttk.Button(win, text="Đóng", command=win.destroy, bootstyle=SECONDARY, style="ActionSecondary.TButton").pack(pady=14)

    def on_closing(self):
        if messagebox.askokcancel("Thoát", "Bạn có chắc muốn thoát ứng dụng?"):
            self.root.quit()
            self.root.destroy()


# ==================== MAIN ====================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 KHỞI ĐỘNG TELCO CUSTOMER CHURN PREDICTION")
    print("=" * 60)

    THEME = "flatly"  # thử: 'darkly', 'cyborg', 'superhero', 'minty', ...
    print(f"🎨 Theme: {THEME}")
    print(f"📁 BASE_DIR: {BASE_DIR}")

    model_ok = os.path.exists(rpath("telco_churn_pipeline.joblib")) or os.path.exists(rpath("telco_churn_model.pkl"))
    model_name = "telco_churn_pipeline.joblib" if os.path.exists(rpath("telco_churn_pipeline.joblib")) else "telco_churn_model.pkl"
    print(f"📊 Model present: {'OK' if model_ok else 'MISSING'} ({model_name})")

    logo_ok = os.path.exists(rpath("LOGO FONT BLACK.png"))
    print(f"🖼️ Logo: {'OK' if logo_ok else 'NOT FOUND (fallback)'}")
    print("-" * 60)

    root = tk.Tk()
    style = Style(theme=THEME)

    app = TelcoChurnApp(root, style)
    root.mainloop()
