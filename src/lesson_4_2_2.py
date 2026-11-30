from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from catboost import CatBoostRegressor
import numpy as np

# загрузка данных
diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target

# разделение данных на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# создание модели CatBoostRegressor
model = CatBoostRegressor()

# задайте сетку гиперпараметров для RandomizedSearchCV
param_distributions = {
    'depth': [3, 4, 5, 6, 7],
    'learning_rate': np.logspace(-3, -1, 5),
    'iterations': [10, 20, 30],
    'l2_leaf_reg': np.logspace(-2, 0, 3)
} 

# создайте и выполните случайный поиск
random_search = RandomizedSearchCV(model, param_distributions, n_iter=100, cv=5, random_state=42, n_jobs=-1)
random_search.fit(X_train, y_train)

# выведите лучшие параметры и оценку точности
print("Лучшие гиперпараметры:", random_search.best_params_)
print("Лучший счёт:", random_search.best_score_)

# обучите модель с лучшими параметрами на всём обучающем наборе
best_model = random_search.best_estimator_

# оцените модель на тестовом наборе
test_score = best_model.score(X_test, y_test)