import os

import psycopg
import pandas as pd
import mlflow
from catboost import CatBoostClassifier
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split

TABLE_NAME = 'clean_users_churn'
TRACKING_SERVER_HOST = "127.0.0.1"
TRACKING_SERVER_PORT = 5001

EXPERIMENT_NAME = 'churn_uliana'
RUN_NAME = "feature_selection"
REGISTRY_MODEL_NAME = 'users_churn_catboost'
FS_ASSETS = "fs_assets"

TARGET_COL = 'target'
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

#----------------------подключение к DB_DESTINATION---------------------
def get_destination_engine():
    """Engine для DB_DESTINATION_*. Читаем TABLE_NAME отсюда."""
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
        pool_size=2,          # Максимум постоянных соединений в пуле
        max_overflow=1,       # Временные соединения сверх pool_size
        pool_pre_ping=True,   # Проверка соединения перед использованием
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

#-----------------------загрузка TABLE_NAME из DB_DESTINATION--------------------
def load_clean_users_churn(table_name: str = TABLE_NAME) -> pd.DataFrame:
    """Загружает таблицу TABLE_NAME из DB_DESTINATION."""
    engine = get_destination_engine()
    try:
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, engine)
        print(f"✅ Загружено {len(df)} строк из '{table_name}'")
        return df
    except Exception as e:
        print(f"❌ Ошибка загрузки '{table_name}': {e}")
        raise
    finally:
        engine.dispose()


#-----------------------загрузка TABLE_NAME из DB_DESTINATION в df--------------------
df = load_clean_users_churn()

# ---------- препроцессинг ---------------------------------------------------------
missing = [c for c in CAT_FEATURES + NUM_FEATURES if c not in df.columns]
if missing:
    raise ValueError(f"Нет колонок в df: {missing}")

X = df[NUM_FEATURES + CAT_FEATURES].copy()

# total_charges в Telco-churn часто приходит строкой
X["total_charges"] = pd.to_numeric(X["total_charges"], errors="coerce")

# категории -> коды (RandomForest не принимает строки)
for c in CAT_FEATURES:
    X[c] = X[c].astype("category").cat.codes  # NaN -> -1

X[NUM_FEATURES] = X[NUM_FEATURES].fillna(-999)

y = df[TARGET_COL].astype(int)

# ---------- Train/test split -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

# ---------- Отбор признаков: SFS и SBS -------------------------------------------
estimator = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

sfs = SFS(
    estimator=estimator,
    k_features=10,
    forward=True,
    floating=False,
    scoring="roc_auc",
    cv=4,
    n_jobs=-1,
    verbose=2,
)
sbs = SFS(
    estimator=estimator,
    k_features=10,
    forward=False,
    floating=False,
    scoring="roc_auc",
    cv=4,
    n_jobs=-1,
    verbose=2,
)

sfs = sfs.fit(X_train, y_train)
sbs = sbs.fit(X_train, y_train)

top_sfs = list(sfs.k_feature_names_)
top_sbs = list(sbs.k_feature_names_)

print("\nSequential Forward Selection (k=10)")
print("CV Score:", sfs.k_score_)
print("Features:", top_sfs)

print("\nSequential Backward Selection (k=10)")
print("CV Score:", sbs.k_score_)
print("Features:", top_sbs)

# ---------- Сохраняем метрики отбора локально ------------------------------------
sfs_df = pd.DataFrame.from_dict(sfs.get_metric_dict()).T
sbs_df = pd.DataFrame.from_dict(sbs.get_metric_dict()).T

os.makedirs(FS_ASSETS, exist_ok=True)

sfs_path = f"{FS_ASSETS}/sfs.csv"
sbs_path = f"{FS_ASSETS}/sbs.csv"

sfs_df.to_csv(sfs_path, index=False)
sbs_df.to_csv(sbs_path, index=False)

print(f"✅ Сохранено: {sfs_path}")
print(f"✅ Сохранено: {sbs_path}")

# --------------графики отбора признаков для методов SFS и SBS--------------------
fig, ax = plot_sfs(sfs.get_metric_dict(), kind='std_dev')
plt.title('Sequential Forward Selection (w. StdDev)')
plt.grid()
fig.savefig(f"{FS_ASSETS}/sfs.png", bbox_inches="tight", dpi=150)
plt.show()
plt.close(fig)

fig, ax = plot_sfs(sbs.get_metric_dict(), kind='std_dev')
plt.title('Sequential Backward Selection (w. StdDev)')
plt.grid()
fig.savefig(f"{FS_ASSETS}/sbs.png", bbox_inches="tight", dpi=150)
plt.show()
plt.close(fig)

# --------------сохранение через MLFlow-------------------
# создаём эксперимент, если его ещё нет
mlflow.set_tracking_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")

experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
    print(f"✅ Создан эксперимент '{EXPERIMENT_NAME}' (id={experiment_id})")
else:
    experiment_id = experiment.experiment_id
    print(f"✅ Используем существующий эксперимент '{EXPERIMENT_NAME}' (id={experiment_id})")

with mlflow.start_run(run_name=f"{RUN_NAME}_intersection_and_union", experiment_id=experiment_id) as run:
    run_id = run.info.run_id

    # заливаем весь каталог FS_ASSETS в artifact root (S3)
    mlflow.log_artifacts(FS_ASSETS)

    # дополнительно логируем метрики отбора
    mlflow.log_metric("sfs_best_cv_score", float(sfs.k_score_))
    mlflow.log_metric("sbs_best_cv_score", float(sbs.k_score_))

    print(f"✅ Артефакты залогированы в run_id={run_id}")

# --------------признаки, отобранные путём пересечения и объединения-------------------
interc_features = list(set(top_sbs) & set(top_sfs))
union_features = list(set(top_sbs) | set(top_sfs))

print("\nIntersection features:", interc_features)
print("Union features:", union_features)