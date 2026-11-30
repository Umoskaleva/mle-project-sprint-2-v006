import os

import psycopg
import pandas as pd
import mlflow
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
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


EXPERIMENT_NAME = 'users_churn_random_search'
RUN_NAME = 'model_random_search'
REGISTRY_MODEL_NAME = 'users_churn_model_random_search'


features = ["monthly_charges", "total_charges", "senior_citizen"]
target = "target"


split_column = "split"
stratify_column = target
test_size = 0.2



#----------------------достанем из TABLE_NAME нужный df---------------------------------------------
df = load_clean_users_churn(TABLE_NAME).copy()


# -----------------добавляем в df колонку split--------------------------------------
def split_clean_users_churn(
    df: pd.DataFrame,
    target_col: str = "target",
    split_col: str = "split",
    test_size: float = 0.2,
    random_state: int = 42,
    train_value: str = "train",
    test_value: str = "test",
) -> pd.DataFrame:
    """
    Делит DataFrame на train/test стратифицированно по целевому признаку
    и возвращает копию с добавленной колонкой `split`.
    Параметры
    ----------
    df : pd.DataFrame
        Исходные данные (таблица clean_users_churn).
    target_col : str
        Колонка с целевой переменной для стратификации.
    split_col : str
        Имя колонки, куда записывается метка разбиения.
    test_size : float
        Доля тестовой выборки.
    random_state : int
        Seed для воспроизводимости.
    train_value, test_value : str
        Значения меток в колонке split.
    Возвращает
    ----------
    pd.DataFrame
        Копия df с колонкой `split` ('train' / 'test').
    """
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
    print(
        f"[split_clean_users_churn] OK: колонка '{split_col}' создана. "
    )
    return df


df = split_clean_users_churn(
    df=df,
    target_col=target,
    split_col=split_column,
    test_size=test_size,
)


train_mask = df[split_column] == "train"
test_mask = df[split_column] == "test"

X_train = df.loc[train_mask, features]
X_test = df.loc[test_mask, features]
y_train = df.loc[train_mask, target]
y_test = df.loc[test_mask, target]


print(f"Размер выборки для обучения: {X_train.shape}")
print(f"Размер выборки для теста: {X_test.shape}")


loss_function = "Logloss"
task_type = 'CPU'
random_seed = 0
iterations = 300
verbose = False


params = {
    "iterations": [100, 200, 300, 500],
    "depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "l2_leaf_reg": [1, 3, 5, 7, 9],
    "border_count": [32, 64, 128],
    "random_strength": [0.5, 1, 2],
}


model = CatBoostClassifier(
    loss_function=loss_function,
    task_type=task_type,
    random_seed=random_seed,
    iterations=iterations,
    verbose=verbose,
)


cv = RandomizedSearchCV(
    estimator=model,
    param_distributions=params,
    n_iter=20,
    scoring="roc_auc",
    cv=5,
    random_state=random_seed,
    n_jobs=-1,
    verbose=1,
)


clf = cv.fit(X_train, y_train)


os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv("MLFLOW_S3_ENDPOINT_URL", "")
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID", "")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY", "")


mlflow.set_tracking_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")
mlflow.set_registry_uri(f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}")


cv_results = clf.cv_results_


best_params = clf.best_params_


model = CatBoostClassifier(
    loss_function=loss_function,
    task_type=task_type,
    random_seed=random_seed,
    verbose=verbose,
    **best_params,
)


model.fit(X_train, y_train)


prediction = model.predict(X_test)
probas = model.predict_proba(X_test)[:, 1]


# расчёт метрик качества
metrics = {}


tn, fp, fn, tp = confusion_matrix(y_test, prediction).ravel()
err1 = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # ложноположительные (ошибка I рода)
err2 = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # ложноотрицательные (ошибка II рода)
auc = roc_auc_score(y_test, probas)
precision = precision_score(y_test, prediction)
recall = recall_score(y_test, prediction)
f1 = f1_score(y_test, prediction)
logloss = log_loss(y_test, probas)


# сохранение метрик в словарь
metrics["err1"] = err1
metrics["err2"] = err2
metrics["auc"] = auc
metrics["precision"] = precision
metrics["recall"] = recall
metrics["f1"] = f1
metrics["logloss"] = logloss


# дополнительные метрики из результатов кросс-валидации
metrics["mean_fit_time"] = cv_results["mean_fit_time"].mean()
metrics['std_fit_time'] = cv_results['std_fit_time'].mean()
metrics["mean_test_score"] = cv_results["mean_test_score"].mean()
metrics['std_test_score'] = cv_results['std_test_score'].mean()
metrics['best_score'] = clf.best_score_


# настройки для логирования в MLFlow
pip_requirements = "requirements.txt"
signature = mlflow.models.infer_signature(X_train, model.predict(X_train))
input_example = X_train.head(5)


experiment_id = mlflow.set_experiment(EXPERIMENT_NAME).experiment_id


with mlflow.start_run(run_name=RUN_NAME, experiment_id=experiment_id) as run:
    # параметры модели
    mlflow.log_params(best_params)
    mlflow.log_params({
        "loss_function": loss_function,
        "task_type": task_type,
        "random_seed": random_seed,
        "features": ", ".join(features),
    })


    # метрики
    mlflow.log_metrics(metrics)


    # модель
    mlflow.catboost.log_model(
        cb_model=model,
        name="model",
        signature=signature,
        input_example=input_example,
        pip_requirements=pip_requirements,
        registered_model_name=REGISTRY_MODEL_NAME,
    )