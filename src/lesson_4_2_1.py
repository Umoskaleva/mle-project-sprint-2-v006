from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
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

# задайте сетку гиперпараметров для GridSearchCV
param_distributions = {
    'depth': [3, 4, 5, 6, 7],
    'learning_rate': [0.01, 0.1, 0.9],
    'iterations': [1, 2, 3],
    'l2_leaf_reg': [1, 5, 10, 15, 20],
}

# создайте и выполните случайный поиск
grid_search  = GridSearchCV(estimator=model,param_grid=param_distributions,cv=3)
grid_search.fit(X_train, y_train)

# выведите лучшие параметры и оценку точности
print("Лучшие гиперпараметры:", grid_search.best_params_)
print("Лучший счет:", grid_search.best_score_)

# обучите модель с лучшими параметрами на всем обучающем наборе
best_model = grid_search.best_estimator_

# оцените модель на тестовом наборе
test_score = best_model.score(X_test, y_test)
