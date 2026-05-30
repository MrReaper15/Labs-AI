# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Загрузка и подготовка датасета
# ------------------------------
try:
    df = pd.read_csv('mpg_preprocessed.csv')
    print("Датасет 'mpg_preprocessed.csv' успешно загружен.")
except FileNotFoundError:
    print("Файл 'mpg_preprocessed.csv' не найден. Выполняем подготовку данных заново...")
    df_raw = sns.load_dataset('mpg')
    print("Данные 'mpg' загружены из seaborn.")
    
    # Заполнение пропусков
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_raw.select_dtypes(include=['object', 'category']).columns.tolist()
    
    for col in numeric_cols:
        if df_raw[col].isnull().any():
            df_raw[col].fillna(df_raw[col].median(), inplace=True)
    for col in categorical_cols:
        if df_raw[col].isnull().any():
            df_raw[col].fillna(df_raw[col].mode()[0], inplace=True)
    
    # Нормализация числовых признаков
    scaler = MinMaxScaler()
    df_normalized = df_raw.copy()
    df_normalized[numeric_cols] = scaler.fit_transform(df_normalized[numeric_cols])
    
    # One-hot кодирование категориальных признаков
    categorical_to_encode = [col for col in categorical_cols if df_raw[col].nunique() > 1]
    df = pd.get_dummies(df_normalized, columns=categorical_to_encode, drop_first=True)
    df.to_csv('mpg_preprocessed.csv', index=False)
    print("Данные подготовлены и сохранены как 'mpg_preprocessed.csv'.")

# ---------- ДОБАВЛЕНА ПРОВЕРКА НА NaN ----------
print("\nПроверка наличия пропущенных значений:")
print("До очистки:", df.isnull().sum().sum(), "пропусков")
if df.isnull().sum().sum() > 0:
    print("Обнаружены NaN! Удаляем строки с пропусками...")
    df = df.dropna()
    print("После удаления строк с NaN:", df.shape)
else:
    print("Пропусков нет.")

print(f"Итоговая размерность датасета: {df.shape}")
print("Первые 5 строк:")
print(df.head())

# ------------------------------
# 2. Разделение на обучающую и тестовую выборки
# ------------------------------
целевая_переменная = 'mpg'
признаки = df.drop(целевая_переменная, axis=1)
целевая = df[целевая_переменная]

признаки_обуч, признаки_тест, целевая_обуч, целевая_тест = train_test_split(
    признаки, целевая, test_size=0.2, random_state=42
)
print(f"\nРазмер обучающей выборки: {признаки_обуч.shape[0]} строк")
print(f"Размер тестовой выборки: {признаки_тест.shape[0]} строк")

# ------------------------------
# 3. Задача регрессии
# ------------------------------
print("\n" + "="*50)
print("ЗАДАЧА РЕГРЕССИИ: предсказание нормализованного MPG")
print("="*50)

# Базовая линейная регрессия
лин_рег = LinearRegression()
лин_рег.fit(признаки_обуч, целевая_обуч)
предсказания_лин = лин_рег.predict(признаки_тест)

mae_лин = mean_absolute_error(целевая_тест, предсказания_лин)
mse_лин = mean_squared_error(целевая_тест, предсказания_лин)
rmse_лин = np.sqrt(mse_лин)
r2_лин = r2_score(целевая_тест, предсказания_лин)

print("\n=== Базовая линейная регрессия ===")
print(f"MAE: {mae_лин:.4f}")
print(f"MSE: {mse_лин:.4f}")
print(f"RMSE: {rmse_лин:.4f}")
print(f"R² : {r2_лин:.4f}")

# Улучшенная Ridge-регрессия
ridge = Ridge()
сетка = {'alpha': [0.01, 0.1, 1, 10, 100]}
ridge_поиск = GridSearchCV(ridge, сетка, cv=5, scoring='r2')
ridge_поиск.fit(признаки_обуч, целевая_обуч)
лучшая_ridge = ridge_поиск.best_estimator_
предсказания_ridge = лучшая_ridge.predict(признаки_тест)

mae_ridge = mean_absolute_error(целевая_тест, предсказания_ridge)
mse_ridge = mean_squared_error(целевая_тест, предсказания_ridge)
rmse_ridge = np.sqrt(mse_ridge)
r2_ridge = r2_score(целевая_тест, предсказания_ridge)

print("\n=== Улучшенная модель: Ridge-регрессия ===")
print(f"Лучший alpha: {ridge_поиск.best_params_['alpha']}")
print(f"MAE: {mae_ridge:.4f}")
print(f"MSE: {mse_ridge:.4f}")
print(f"RMSE: {rmse_ridge:.4f}")
print(f"R² : {r2_ridge:.4f}")

if r2_ridge > r2_лин:
    print(f"\nУлучшение: R² вырос с {r2_лин:.4f} до {r2_ridge:.4f}")
else:
    print("\nБазовая модель не хуже.")

# Визуализация
лучшие_предсказания = предсказания_ridge if r2_ridge > r2_лин else предсказания_лин
plt.figure(figsize=(6,5))
plt.scatter(целевая_тест, лучшие_предсказания, alpha=0.6)
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel("Истинные значения")
plt.ylabel("Предсказанные значения")
plt.title("Регрессия: предсказания vs истина")
plt.grid(True)
plt.show()

# ------------------------------
# 4. Задача классификации
# ------------------------------
print("\n" + "="*50)
print("ЗАДАЧА КЛАССИФИКАЦИИ: категория экономичности")
print("="*50)

# Разбиение на классы
нижний = целевая.quantile(0.33)
верхний = целевая.quantile(0.66)

def в_класс(x):
    if x <= нижний:
        return 0
    elif x <= верхний:
        return 1
    else:
        return 2

целевая_обуч_класс = целевая_обуч.apply(в_класс)
целевая_тест_класс = целевая_тест.apply(в_класс)

print(f"Границы: низкий ≤ {нижний:.3f} < средний ≤ {верхний:.3f} < высокий")
print("Распределение в обучении:", целевая_обуч_класс.value_counts().sort_index().to_dict())
print("Распределение в тесте:", целевая_тест_класс.value_counts().sort_index().to_dict())

# Базовая логистическая регрессия
лог_рег = LogisticRegression(max_iter=1000, random_state=42)
лог_рег.fit(признаки_обуч, целевая_обуч_класс)
предсказания_класс = лог_рег.predict(признаки_тест)
точность = accuracy_score(целевая_тест_класс, предсказания_класс)

print("\n=== Базовая логистическая регрессия ===")
print(f"Accuracy: {точность:.4f}")
print(classification_report(целевая_тест_класс, предсказания_класс, 
                            target_names=['низкий', 'средний', 'высокий']))

# Матрица ошибок
ConfusionMatrixDisplay.from_predictions(целевая_тест_класс, предсказания_класс,
                                        display_labels=['низкий', 'средний', 'высокий'])
plt.title("Матрица ошибок (базовая)")
plt.show()

# Улучшенная модель с подбором C
сетка_лог = {'C': [0.01, 0.1, 1, 10, 100], 'solver': ['lbfgs', 'liblinear']}
лог_поиск = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42),
                         сетка_лог, cv=5, scoring='accuracy')
лог_поиск.fit(признаки_обуч, целевая_обуч_класс)
лучшая_лог = лог_поиск.best_estimator_
предсказания_улучш = лучшая_лог.predict(признаки_тест)
точность_улучш = accuracy_score(целевая_тест_класс, предсказания_улучш)

print("\n=== Улучшенная логистическая регрессия ===")
print(f"Лучшие параметры: {лог_поиск.best_params_}")
print(f"Accuracy: {точность_улучш:.4f}")
print(classification_report(целевая_тест_класс, предсказания_улучш,
                            target_names=['низкий', 'средний', 'высокий']))

if точность_улучш > точность:
    print(f"Улучшение: точность выросла с {точность:.4f} до {точность_улучш:.4f}")
else:
    print("Улучшения не достигнуто.")

ConfusionMatrixDisplay.from_predictions(целевая_тест_класс, предсказания_улучш,
                                        display_labels=['низкий', 'средний', 'высокий'])
plt.title("Матрица ошибок (улучшенная)")
plt.show()

# ------------------------------
# 5. Итоги
# ------------------------------
print("\n" + "="*50)
print("ИТОГИ")
print("="*50)
print("Регрессия: лучшая модель -", 
      "Ridge" if r2_ridge > r2_лин else "Линейная", 
      f"(R² = {max(r2_лин, r2_ridge):.4f})")
print("Классификация: лучшая точность =", max(точность, точность_улучш))