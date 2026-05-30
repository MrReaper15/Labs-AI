import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             classification_report, confusion_matrix, roc_curve, auc)

# Проверка версии sklearn для совместимости с OneHotEncoder
import sklearn
from packaging import version
sklearn_version = version.parse(sklearn.__version__)

def make_onehot(drop='first'):
    if sklearn_version >= version.parse('1.2'):
        return OneHotEncoder(drop=drop, sparse_output=False)
    else:
        return OneHotEncoder(drop=drop, sparse=False)

# ---------------------------
# 1. Загрузка и первичная обработка данных
# ---------------------------
try:
    df = sns.load_dataset('mpg')
    print("Данные 'mpg' загружены из seaborn.")
except Exception:
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
    df = pd.read_csv(url)
    print("Данные загружены из CSV по URL.")

if 'name' in df.columns:
    df.drop('name', axis=1, inplace=True)

# Исправлено: добавлен тип 'string' для корректного выбора строковых столбцов
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

# Исправлено: inplace=True заменён на прямое присваивание
for col in numeric_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())
for col in categorical_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

print("Пропуски заполнены.")

# ---------------------------
# 2. Подготовка данных для регрессии и классификации
# ---------------------------
target_reg = 'mpg'
X = df.drop(target_reg, axis=1)
y_reg = df[target_reg]

classification_possible = 'origin' in df.columns
if classification_possible:
    y_clf = (df['origin'] == 'usa').astype(int)
    X_clf = X.drop('origin', axis=1)
else:
    print("Столбец 'origin' не найден, классификация невозможна.")

X_reg = X.copy()

# ---------------------------
# 3. Разделение данных
# ---------------------------
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)
print(f"Регрессия: обучающая {X_reg_train.shape}, тестовая {X_reg_test.shape}")

if classification_possible:
    X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    print(f"Классификация: обучающая {X_clf_train.shape}, тестовая {X_clf_test.shape}")

# ---------------------------
# 4. Предобработка признаков
# ---------------------------
numeric_features = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model_year']
categorical_features = ['origin']

# Регрессия с one-hot
preprocessor_reg = ColumnTransformer([
    ('num', MinMaxScaler(), numeric_features),
    ('cat', make_onehot(drop='first'), categorical_features)
])
X_reg_train_proc = preprocessor_reg.fit_transform(X_reg_train)
X_reg_test_proc = preprocessor_reg.transform(X_reg_test)

# Имена признаков (работает в разных версиях sklearn)
if hasattr(preprocessor_reg.named_transformers_['cat'], 'get_feature_names_out'):
    cat_names = preprocessor_reg.named_transformers_['cat'].get_feature_names_out(categorical_features)
else:
    cat_names = [f'origin_{cat}' for cat in preprocessor_reg.named_transformers_['cat'].categories_[0][1:]]
feature_names_reg = numeric_features + list(cat_names)
X_reg_train_proc = pd.DataFrame(X_reg_train_proc, columns=feature_names_reg)
X_reg_test_proc = pd.DataFrame(X_reg_test_proc, columns=feature_names_reg)

# Классификация (только числа)
if classification_possible:
    preprocessor_clf = ColumnTransformer([('num', MinMaxScaler(), numeric_features)])
    X_clf_train_proc = preprocessor_clf.fit_transform(X_clf_train)
    X_clf_test_proc = preprocessor_clf.transform(X_clf_test)
    X_clf_train_proc = pd.DataFrame(X_clf_train_proc, columns=numeric_features)
    X_clf_test_proc = pd.DataFrame(X_clf_test_proc, columns=numeric_features)

# ---------------------------
# 5. Регрессия
# ---------------------------
regressor = DecisionTreeRegressor(random_state=42, max_depth=5)
regressor.fit(X_reg_train_proc, y_reg_train)
y_reg_pred = regressor.predict(X_reg_test_proc)

mae = mean_absolute_error(y_reg_test, y_reg_pred)
mse = mean_squared_error(y_reg_test, y_reg_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_reg_test, y_reg_pred)

print("\n=== РЕГРЕССИЯ ===")
print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R2: {r2:.3f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_reg_test, y_reg_pred, alpha=0.6, edgecolors='k')
plt.plot([y_reg_test.min(), y_reg_test.max()], [y_reg_test.min(), y_reg_test.max()], 'r--')
plt.xlabel("Истинные mpg")
plt.ylabel("Предсказанные mpg")
plt.title("Регрессия: предсказания")
plt.grid(True)
plt.show()

plt.figure(figsize=(20, 10))
plot_tree(regressor, feature_names=feature_names_reg, filled=True, rounded=True, fontsize=8)
plt.title("Дерево регрессии")
plt.show()

# ---------------------------
# 6. Классификация с ROC-кривой
# ---------------------------
if classification_possible:
    classifier = DecisionTreeClassifier(random_state=42, max_depth=4)
    classifier.fit(X_clf_train_proc, y_clf_train)
    y_clf_pred = classifier.predict(X_clf_test_proc)
    y_clf_proba = classifier.predict_proba(X_clf_test_proc)[:, 1]

    print("\n=== КЛАССИФИКАЦИЯ (США / не-США) ===")
    print(classification_report(y_clf_test, y_clf_pred, target_names=['не-США', 'США']))

    # Матрица ошибок
    cm = confusion_matrix(y_clf_test, y_clf_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['не-США', 'США'], yticklabels=['не-США', 'США'])
    plt.xlabel("Предсказание")
    plt.ylabel("Истина")
    plt.title("Матрица ошибок")
    plt.show()

    # ROC-кривая вручную
    fpr, tpr, _ = roc_curve(y_clf_test, y_clf_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'Дерево решений (AUC = {roc_auc:.2f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label="Случайный классификатор")
    plt.xlabel("Доля ложных положительных (FPR)")
    plt.ylabel("Доля верных положительных (TPR)")
    plt.title("ROC-кривая")
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"AUC = {roc_auc:.3f}")

    plt.figure(figsize=(15, 8))
    plot_tree(classifier, feature_names=numeric_features, filled=True, rounded=True,
              fontsize=8, class_names=['не-США', 'США'])
    plt.title("Дерево классификации")
    plt.show()
else:
    print("\nКлассификация пропущена.")