# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, roc_auc_score
)

# ==================== ЧАСТЬ 1: ПРЕДОБРАБОТКА ДАННЫХ (как в первой лабораторной) ====================

print("=== Часть 1: Загрузка и предобработка данных ===")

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

# 4. Заполнение пропусков
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

for col in numeric_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"Столбец '{col}': пропуски заполнены медианой = {median_val:.2f}")

for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"Столбец '{col}': пропуски заполнены модой = '{mode_val}'")

# Проверка пропусков после заполнения
print("\n=== Количество пропущенных значений после заполнения ===")
missing_after = df.isnull().sum()
print(missing_after[missing_after > 0])
if missing_after.sum() == 0:
    print("Пропуски успешно заполнены!")
else:
    print("Остались пропуски в столбцах:", missing_after[missing_after > 0].index.tolist())

# 5. Нормализация числовых данных
scaler = MinMaxScaler()
df_normalized = df.copy()
df_normalized[numeric_cols] = scaler.fit_transform(df_normalized[numeric_cols])

print("\n=== Пример нормализованных числовых признаков (первые 5 строк) ===")
print(df_normalized[numeric_cols].head())

# 6. One-hot encoding категориальных признаков
categorical_to_encode = [col for col in categorical_cols if df[col].nunique() > 1]
df_encoded = pd.get_dummies(df_normalized, columns=categorical_to_encode, drop_first=True)

print("\n=== Итоговый датасет после всех преобразований (первые 5 строк) ===")
print(df_encoded.head())

# Сохраняем (не обязательно, но можно)
df_encoded.to_csv('mpg_preprocessed.csv', index=False)
print("\nОбработанный датасет сохранён как 'mpg_preprocessed.csv'.")

print(f"\nРазмерность итогового датасета: {df_encoded.shape}")

# ==================== ЧАСТЬ 2: КЛАССИФИКАЦИЯ ====================

print("\n" + "="*70)
print("=== Часть 2: Решение задачи классификации ===")

# Создание бинарной целевой переменной (эффективный автомобиль, если mpg > медианы)
median_mpg = df_encoded['mpg'].median()
y = (df_encoded['mpg'] > median_mpg).astype(int)  # 1 - выше медианы, 0 - ниже или равно
print(f"\nМедиана mpg (нормализованная): {median_mpg:.4f}")
print(f"Распределение классов:\n{y.value_counts()}")

# Признаки (исключаем целевую переменную)
X = df_encoded.drop(columns=['mpg'])

# Разделение на обучающую и тестовую выборки (30% тест, стратификация)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\nРазмер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")

# ---------- 1. Случайный лес с OOB ----------
rf_clf = RandomForestClassifier(
    n_estimators=100,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
rf_clf.fit(X_train, y_train)
y_pred_rf = rf_clf.predict(X_test)
y_pred_proba_rf = rf_clf.predict_proba(X_test)[:, 1]

print("\n" + "="*50)
print("СЛУЧАЙНЫЙ ЛЕС")
print(f"OOB оценка точности (на обучающих данных): {rf_clf.oob_score_:.4f}")
print("Метрики на тестовой выборке:")
print(f"  Точность (Accuracy)  : {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"  Полнота (Recall)     : {recall_score(y_test, y_pred_rf):.4f}")
print(f"  Точность (Precision) : {precision_score(y_test, y_pred_rf):.4f}")
print(f"  F-мера (F1-score)    : {f1_score(y_test, y_pred_rf):.4f}")
print(f"  ROC AUC              : {roc_auc_score(y_test, y_pred_proba_rf):.4f}")

# ---------- 2. AdaBoost ----------
ada_clf = AdaBoostClassifier(n_estimators=100, random_state=42)
ada_clf.fit(X_train, y_train)
y_pred_ada = ada_clf.predict(X_test)
y_pred_proba_ada = ada_clf.predict_proba(X_test)[:, 1]

print("\n" + "="*50)
print("AdaBoost")
print("Метрики на тестовой выборке:")
print(f"  Точность (Accuracy)  : {accuracy_score(y_test, y_pred_ada):.4f}")
print(f"  Полнота (Recall)     : {recall_score(y_test, y_pred_ada):.4f}")
print(f"  Точность (Precision) : {precision_score(y_test, y_pred_ada):.4f}")
print(f"  F-мера (F1-score)    : {f1_score(y_test, y_pred_ada):.4f}")
print(f"  ROC AUC              : {roc_auc_score(y_test, y_pred_proba_ada):.4f}")

# ---------- 3. Градиентный бустинг ----------
gb_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_clf.fit(X_train, y_train)
y_pred_gb = gb_clf.predict(X_test)
y_pred_proba_gb = gb_clf.predict_proba(X_test)[:, 1]

print("\n" + "="*50)
print("Градиентный бустинг")
print("Метрики на тестовой выборке:")
print(f"  Точность (Accuracy)  : {accuracy_score(y_test, y_pred_gb):.4f}")
print(f"  Полнота (Recall)     : {recall_score(y_test, y_pred_gb):.4f}")
print(f"  Точность (Precision) : {precision_score(y_test, y_pred_gb):.4f}")
print(f"  F-мера (F1-score)    : {f1_score(y_test, y_pred_gb):.4f}")
print(f"  ROC AUC              : {roc_auc_score(y_test, y_pred_proba_gb):.4f}")

# ---------- 4. Построение ROC-кривых ----------
plt.figure(figsize=(8, 6))

# Случайный лес
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
auc_rf = roc_auc_score(y_test, y_pred_proba_rf)
plt.plot(fpr_rf, tpr_rf, label=f'Случайный лес (AUC = {auc_rf:.3f})', lw=2)

# AdaBoost
fpr_ada, tpr_ada, _ = roc_curve(y_test, y_pred_proba_ada)
auc_ada = roc_auc_score(y_test, y_pred_proba_ada)
plt.plot(fpr_ada, tpr_ada, label=f'AdaBoost (AUC = {auc_ada:.3f})', lw=2)

# Градиентный бустинг
fpr_gb, tpr_gb, _ = roc_curve(y_test, y_pred_proba_gb)
auc_gb = roc_auc_score(y_test, y_pred_proba_gb)
plt.plot(fpr_gb, tpr_gb, label=f'Градиентный бустинг (AUC = {auc_gb:.3f})', lw=2)

# Диагональ (случайный классификатор)
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Случайный (AUC=0.5)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Доля ложных положительных срабатываний (FPR)')
plt.ylabel('Доля истинных положительных срабатываний (TPR)')
plt.title('ROC-кривые для методов бэггинга и бустинга')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150)
plt.show()

print("\nГрафик ROC-кривых сохранён как 'roc_curves.png'")

# ---------- 5. Важность признаков (для случайного леса) ----------
feature_importance = pd.DataFrame({
    'признак': X.columns,
    'важность': rf_clf.feature_importances_
}).sort_values('важность', ascending=False).head(10)

print("\nТоп-10 важных признаков (Случайный лес):")
print(feature_importance.to_string(index=False))