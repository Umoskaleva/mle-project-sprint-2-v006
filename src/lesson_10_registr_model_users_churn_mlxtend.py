import os
import ast

import psycopg  # noqa: F401
import pandas as pd
import numpy as np
import mlflow
import mlflow.catboost
from catboost import CatBoostClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------ константы
TABLE_NAME = "clean_users_churn"
TRACKING_SERVER_HOST = "127.0.0.1"
TRACKING_SERVER_PORT = 5001

EXPERIMENT_UNION = "feature_selection_union"
EXPERIMENT_INTERSECTION = "feature_selection_intersection"

REGISTRY_MODEL_UNION = "users_churn_catboost_union"
REGISTRY_MODEL_INTERSECTION = "users_churn_catboost_intersection"

# путь к уже посчитанным результатам отбора признаков
FS_ASSETS = r"D:\_ML инженер\Проекты\mlflow\спринт 2\спринт2урок13\mle-project-sprint-2-v006\fs_assets"
COMPARE_ASSETS = "compare_assets"

TARGET_COL = "target"
TEST_SIZE = 0.2
RANDOM_STATE = 42

CAT_FEATURES = [
    "type", "payment_method", "internet_service", "gender",
    "paperless_billing", "online_security", "online_backup",
    "device_protection", "tech_support", "streaming_tv",
    "streaming_movies", "partner", "dependents", "multiple_lines",
]
NUM_FEATURES = ["monthly_charges", "total_charges", "senior_citizen"]

load_dotenv()


# --------------------------------------------------------- подключение к БД
def get_destination_engine():
    host = os.getenv("DB_DESTINATION_HOST")
    port = os.getenv("DB_DESTINATION_PORT")
    db_name = os.getenv("DB_DESTINATION_NAME")
    username = os.getenv("DB_DESTINATION_USER")
    password = os.getenv("DB_DESTINATION_PASSWORD")
    if not all([host, port, db_name, username, password]):
        raise ValueError("Не все переменные окружения для destination заданы")

    dsn = (
        f"postgresql+psycopg://{username}:{password}"
        f"@{host}:{port}/{db_name}?sslmode=disable"
    )
    engine = create_engine(
        dsn,
        pool_size=2,
        max_overflow=1,
        pool_pre_ping=True,
        pool_recycle=300,
    )
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print(f"✅ Подключение к destination '{db_name}' на {host}:{port}")
    except Exception as e:
        print(f"❌ Не удалось подключиться к destination: {e}")
        engine.dispose()
        raise
    return engine


def load_clean_users_churn(table_name: str = TABLE_NAME) -> pd.DataFrame:
    engine = get_destination_engine()
    try:
        df = pd.read_sql(f"SELECT * FROM {table_name}", engine)
        print(f"✅ Загружено {len(df)} строк из '{table_name}'")
        return df
    except Exception as e:
        print(f"❌ Ошибка загрузки '{table_name}': {e}")
        raise
    finally:
        engine.dispose()


# ---------------------------------------------------------- препроцессинг
def prepare_data(df: pd.DataFrame):
    missing = [c for c in CAT_FEATURES + NUM_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Нет колонок в df: {missing}")

    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    X["total_charges"] = pd.to_numeric(X["total_charges"], errors="coerce")
    # категориальные оставляем строками — CatBoost умеет с ними работать
    for c in CAT_FEATURES:
        X[c] = X[c].fillna("missing").astype(str)
    X[NUM_FEATURES] = X[NUM_FEATURES].fillna(-999)

    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


# --------------------------------------- загрузка отобранных признаков
def load_selected_features(fs_dir: str):
    """
    Читает sfs.csv и sbs.csv из fs_dir, возвращает (top_sfs, top_sbs)
    — списки имён признаков из последней строки (k_features).
    """
    sfs_path = os.path.join(fs_dir, "sfs.csv")
    sbs_path = os.path.join(fs_dir, "sbs.csv")

    for p in (sfs_path, sbs_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Не найден файл: {p}")

    def _extract_last_feature_names(path: str) -> list[str]:
        df = pd.read_csv(path)
        last = df.iloc[-1]["feature_names"]
        if isinstance(last, str):
            try:
                parsed = ast.literal_eval(last)
            except (ValueError, SyntaxError):
                parsed = [x.strip() for x in last.strip("()").split(",") if x.strip()]
        else:
            parsed = last
        return [str(x) for x in parsed]

    top_sfs = _extract_last_feature_names(sfs_path)
    top_sbs = _extract_last_feature_names(sbs_path)

    print(f"✅ Загружены признаки SFS ({len(top_sfs)}): {top_sfs}")
    print(f"✅ Загружены признаки SBS ({len(top_sbs)}): {top_sbs}")
    return top_sfs, top_sbs


# ----------------------------------------------------------- обучение модели
def train_catboost(X_train, y_train, X_test, y_test, features):
    cat_in_set = [c for c in features if c in CAT_FEATURES]
    num_in_set = [c for c in features if c in NUM_FEATURES]
    feat_order = num_in_set + cat_in_set  # стабильный порядок

    Xtr = X_train[feat_order]
    Xte = X_test[feat_order]

    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=RANDOM_STATE,
        cat_features=cat_in_set if cat_in_set else None,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(Xtr, y_train, eval_set=(Xte, y_test), use_best_model=False)

    metrics = {}
    for split_name, Xs, ys in (("train", Xtr, y_train), ("test", Xte, y_test)):
        proba = model.predict_proba(Xs)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics[f"{split_name}_roc_auc"] = roc_auc_score(ys, proba)
        metrics[f"{split_name}_accuracy"] = accuracy_score(ys, pred)
        metrics[f"{split_name}_f1"] = f1_score(ys, pred)
        metrics[f"{split_name}_precision"] = precision_score(ys, pred, zero_division=0)
        metrics[f"{split_name}_recall"] = recall_score(ys, pred, zero_division=0)

    return model, metrics, feat_order


# ----------------------------------------------------------- MLflow helpers
def ensure_experiment(name: str) -> str:
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name)
        print(f"✅ Создан эксперимент '{name}' (id={exp_id})")
        return exp_id
    print(f"✅ Используем эксперимент '{name}' (id={exp.experiment_id})")
    return exp.experiment_id


def log_and_register(experiment_name, run_name, model, metrics, feat_order,
                     registry_name):
    exp_id = ensure_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name, experiment_id=exp_id) as run:
        mlflow.log_params({
            "model_type": "CatBoostClassifier",
            "features_count": len(feat_order),
            "features": ",".join(feat_order),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        })
        mlflow.log_metrics(metrics)

        os.makedirs(COMPARE_ASSETS, exist_ok=True)
        feat_path = f"{COMPARE_ASSETS}/{run_name}_features.txt"
        with open(feat_path, "w", encoding="utf-8") as f:
            f.write("\n".join(feat_order))
        mlflow.log_artifact(feat_path)

        mlflow.catboost.log_model(
            cb_model=model,
            artifact_path="model",
            registered_model_name=registry_name,
        )
        run_id = run.info.run_id
        print(f"✅ {run_name}: run_id={run_id}, модель '{registry_name}' зарегистрирована")
        return run_id, registry_name


def set_stage(model_name: str, stage: str = "Staging"):
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        print(f"⚠️ Версии модели '{model_name}' не найдены")
        return None
    latest = max(versions, key=lambda v: int(v.version))
    client.transition_model_version_stage(
        name=model_name,
        version=latest.version,
        stage=stage,
        archive_existing_versions=False,
    )
    print(f"✅ Модель '{model_name}' v{latest.version} → {stage}")
    return latest.version


# --------------------------------------------------------------------- main
def main():
    mlflow.set_tracking_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")

    df = load_clean_users_churn()
    X_train, X_test, y_train, y_test = prepare_data(df)

    # --- отбор признаков читаем из fs_assets
    top_sfs, top_sbs = load_selected_features(FS_ASSETS)

    # страховка: если в CSV лежат числовые индексы, а не имена — мапим на колонки
    all_cols = list(X_train.columns)
    if top_sfs and all(str(f).isdigit() for f in top_sfs):
        top_sfs = [all_cols[int(i)] for i in top_sfs]
    if top_sbs and all(str(f).isdigit() for f in top_sbs):
        top_sbs = [all_cols[int(i)] for i in top_sbs]

    union_features = sorted(set(top_sfs) | set(top_sbs))
    inter_features = sorted(set(top_sfs) & set(top_sbs))

    print("\nUnion features:", union_features)
    print("Intersection features:", inter_features)

    if not inter_features:
        raise RuntimeError("Пересечение признаков пусто — нечего обучать.")

    # --- модель на UNION
    model_u, metrics_u, feat_u = train_catboost(
        X_train, y_train, X_test, y_test, union_features
    )
    run_u, name_u = log_and_register(
        EXPERIMENT_UNION, "catboost_union", model_u, metrics_u,
        feat_u, REGISTRY_MODEL_UNION,
    )
    v_u = set_stage(name_u)

    # --- модель на INTERSECTION
    model_i, metrics_i, feat_i = train_catboost(
        X_train, y_train, X_test, y_test, inter_features
    )
    run_i, name_i = log_and_register(
        EXPERIMENT_INTERSECTION, "catboost_intersection", model_i, metrics_i,
        feat_i, REGISTRY_MODEL_INTERSECTION,
    )
    v_i = set_stage(name_i)

    # --- сравнение
    compare = pd.DataFrame({
        "union": metrics_u,
        "intersection": metrics_i,
    })
    compare["diff (union - inter)"] = compare["union"] - compare["intersection"]
    compare = compare.round(4)
    print("\n=== Сравнение моделей ===")
    print(compare.to_string())

    os.makedirs(COMPARE_ASSETS, exist_ok=True)
    cmp_path = f"{COMPARE_ASSETS}/comparison_metrics.csv"
    compare.to_csv(cmp_path)
    print(f"\n✅ Таблица сравнения сохранена: {cmp_path}")
    print(f"   union         -> run_id={run_u}, model={name_u} v{v_u}")
    print(f"   intersection  -> run_id={run_i}, model={name_i} v{v_i}")

    return compare


if __name__ == "__main__":
    main()