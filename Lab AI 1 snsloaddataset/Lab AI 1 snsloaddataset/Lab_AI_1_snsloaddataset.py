# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. Загрузка данных
try:
    import seaborn as sns
    df = sns.load_dataset('mpg')
    print("Данные 'mpg' успешно загружены из seaborn.")
except ImportError:
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
    df = pd.read_csv(url)
    print("Данные загружены из CSV по URL.")

# 2. Вывод первых 5 строк
print("\n=== Первые 5 строк исходных данных ===")
print(df.head())

# 3. Количество пропущенных значений до заполнения
print("\n=== Количество пропущенных значений до заполнения ===")
missing_before = df.isnull().sum()
print(missing_before[missing_before > 0])

# 4. Заполнение пропусков (без inplace=True)
# Определяем числовые столбцы (включая целые и вещественные)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# Определяем категориальные столбцы (объектные, категориальные и строковые)
categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

# Заполнение числовых пропусков медианой
for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)   # вместо inplace=True
        print(f"Столбец '{col}': пропуски заполнены медианой = {median_val:.2f}")

# Заполнение категориальных пропусков модой
for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)     # вместо inplace=True
        print(f"Столбец '{col}': пропуски заполнены модой = '{mode_val}'")

# Проверка, что пропусков больше нет
print("\n=== Количество пропущенных значений после заполнения ===")
missing_after = df.isnull().sum()
print(missing_after[missing_after > 0])
if missing_after.sum() == 0:
    print("Пропуски успешно заполнены! Все столбцы не содержат NaN.")
else:
    print("Остались пропуски в столбцах:", missing_after[missing_after > 0].index.tolist())

# 5. Нормализация числовых данных
scaler = MinMaxScaler()
df_normalized = df.copy()
df_normalized[numeric_cols] = scaler.fit_transform(df_normalized[numeric_cols])  # ← теперь используем df_normalized

print("\n=== Пример нормализованных числовых признаков (первые 5 строк) ===")
print(df_normalized[numeric_cols].head())

# 6. Преобразование категориальных данных (one-hot encoding)
# Кодируем только те категориальные столбцы, у которых больше 1 уникального значения
categorical_to_encode = [col for col in categorical_cols if df[col].nunique() > 1]
df_encoded = pd.get_dummies(df_normalized, columns=categorical_to_encode, drop_first=True)

# 7. Итоговый датасет
print("\n=== Итоговый датасет после всех преобразований (первые 5 строк) ===")
print(df_encoded.head())

# Сохранение в CSV
df_encoded.to_csv('mpg_preprocessed.csv', index=False)
print("\nОбработанный датасет сохранён как 'mpg_preprocessed.csv'.")

print("\n=== Информация об итоговом датасете ===")
print(f"Размерность: {df_encoded.shape}")
print(f"Типы данных:\n{df_encoded.dtypes.value_counts()}")