import os

import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.catboost
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
)
from load_clean_users_churn import load_clean_users_churn


TABLE_NAME = 'clean_users_churn'

TRACKING_SERVER_HOST = "127.0.0.1"
TRACKING_SERVER_PORT = 5001

EXPERIMENT_NAME = 'users_churn_grid2_search'
RUN_NAME = 'model_grid_search'
REGISTRY_MODEL_NAME = 'users_churn_model_grid_search'

features = ["monthly_charges", "total_charges", "senior_citizen"]
target = "target"

split_column = "split"
stratify_column = target
test_size = 0.2


# ---------------------- достанем из TABLE_NAME нужный df ----------------------
df = load_clean_users_churn(TABLE_NAME).copy()


# ----------------- добавление колонки split -----------------
def split_clean_users_churn(
    df: pd.DataFrame,
    target_col: str = "target",
    split_col: str = "split",
    test_size: float = 0.2,
    random_state: int = 42,
    train_value: str = "train",
    test_value: str = "test",
) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(f"Колонка '{target_col}' не найдена")
    df = df.copy()
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
        shuffle=True,
    )
    df[split_col] = test_value
    df.loc[train_idx, split_col] = train_value
    print(f"[split_clean_users_churn] OK: колонка '{split_col}' создана.")
    return df


df = split_clean_users_churn(
    df=df,
    target_col=target,
    split_col=split_column,
    test_size=test_size,
)


loss_function = "Logloss"
task_type = "CPU"
random_seed = 0
iterations = 300
verbose = False


# ВАЖНО: разбиение делаем по колонке split, а не заново через train_test_split,
# иначе train/test будут перемешаны независимо от сохранённой разметки.
train_mask = df[split_column] == "train"
test_mask = df[split_column] == "test"

X_train = df.loc[train_mask, features]
X_test = df.loc[test_mask, features]
y_train = df.loc[train_mask, target]
y_test = df.loc[test_mask, target]

print(f"Размер выборки для обучения: {X_train.shape}")
print(f"Размер выборки для теста: {X_test.shape}")


params = {
    "iterations": [100, 300, 500],
    "depth": [4, 6, 8],
    "learning_rate": [0.01, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5],
    "loss_function": [loss_function],
    "task_type": [task_type],
    "random_seed": [random_seed],
    "verbose": [verbose],
}

model = CatBoostClassifier(
    verbose=verbose,
    iterations=iterations,
    random_seed=random_seed,
    loss_function=loss_function,
    task_type=task_type,
)

cv = GridSearchCV(
    estimator=model,
    param_grid=params,
    scoring="roc_auc",
    cv=5,          # было 2 — слишком мало для оценки качества
    n_jobs=-1,
    verbose=1,
)

clf = cv.fit(X_train, y_train)


os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv("MLFLOW_S3_ENDPOINT_URL", "")
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID", "")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY", "")

mlflow.set_tracking_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")
mlflow.set_registry_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")


cv_results = pd.DataFrame(clf.cv_results_)

best_params = clf.best_params_

model_best = CatBoostClassifier(**best_params)
model_best.fit(X_train, y_train)

prediction = model_best.predict(X_test)
probas = model_best.predict_proba(X_test)[:, 1]


# ---------------------- метрики ----------------------
metrics = {}

# ВАЖНО: confusion_matrix с normalize='all' возвращает доли, порядок: tn, fp, fn, tp.
tn, fp, fn, tp = confusion_matrix(y_test, prediction, normalize="all").ravel()
err1 = fp / (fp + tn) if (fp + tn) > 0 else 0.0
err2 = fn / (fn + tp) if (fn + tp) > 0 else 0.0

auc = roc_auc_score(y_test, probas)
precision = precision_score(y_test, prediction)
recall = recall_score(y_test, prediction)
f1 = f1_score(y_test, prediction)
# ВАЖНО: log_loss должен получать вероятности, а не метки классов.
logloss = log_loss(y_test, probas)

metrics["err1"] = err1
metrics["err2"] = err2
metrics["auc"] = auc
metrics["precision"] = precision
metrics["recall"] = recall
metrics["f1"] = f1
metrics["logloss"] = logloss

metrics["mean_fit_time"] = cv_results["mean_fit_time"].mean()
metrics["std_fit_time"] = cv_results["std_fit_time"].mean()
metrics["mean_test_score"] = cv_results["mean_test_score"].mean()
metrics["std_test_score"] = cv_results["std_test_score"].mean()
metrics["best_score"] = clf.best_score_


# ---------------------- настройки MLflow ----------------------
pip_requirements = "requirements.txt"
signature = mlflow.models.infer_signature(X_test, prediction)
input_example = X_test.head(10)

experiment_id = mlflow.set_experiment(EXPERIMENT_NAME).experiment_id


with mlflow.start_run(run_name=RUN_NAME, experiment_id=experiment_id) as run:
    # 1) CV-объект через sklearn-флейвор. Чтобы не сработала skops-проверка,
    #    явно указываем trusted-типы. Плюс artifact_path вместо name для совместимости.
    mlflow.sklearn.log_model(
        sk_model=cv,
        artifact_path="cv",
        skops_trusted_types=[
            "catboost.core.CatBoostClassifier",
            "sklearn.metrics._ranking.roc_auc_score",
            "sklearn.metrics._scorer._Scorer",
            "sklearn.model_selection._split.StratifiedKFold",
        ],
    )

    # 2) Логирование параметров и метрик
    mlflow.log_params(best_params)
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("features", ", ".join(features))

    mlflow.log_metrics(metrics)

    # 3) Логирование лучшей модели через catboost-флейвор (без skops-проблем)
    mlflow.catboost.log_model(
        cb_model=model_best,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
        pip_requirements=pip_requirements,
        registered_model_name=REGISTRY_MODEL_NAME,
    )