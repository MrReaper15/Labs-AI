# Импорт необходимых библиотек
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# 1. Загрузка и подготовка данных
try:
    X = np.loadtxt('dataIn.txt', dtype=int)
    Y = np.loadtxt('dataOut.txt', dtype=int)
    print("Данные загружены из файлов.")
except FileNotFoundError:
    print("Файлы не найдены. Генерируем корректные тестовые данные...")
    np.random.seed(42)
    X = np.random.randint(0, 2, size=(100, 12))
    Y_class = np.random.randint(0, 2, size=(100,))
    Y = np.zeros((100, 2))
    Y[np.arange(100), Y_class] = 1
    np.savetxt('dataIn.txt', X, fmt='%d')
    np.savetxt('dataOut.txt', Y, fmt='%d')
    print("Тестовые данные сгенерированы.")

# Приведение размерностей: ожидаем X (N, 12), Y (N, 2)
if X.shape[0] == 12 and X.shape[1] > 2:
    X = X.T  # было (12, N) -> (N, 12)
if Y.shape[0] == 2 and Y.shape[1] > 2:
    Y = Y.T  # было (2, N) -> (N, 2)

# Дополнительная проверка: если Y не one-hot (сумма строк не 1), преобразуем
if not np.allclose(np.sum(Y, axis=1), 1):
    print("Выходные данные не в формате one-hot. Выполняется преобразование...")
    Y_class = np.argmax(Y, axis=1) if Y.shape[1] > 1 else Y.flatten()
    Y_new = np.zeros((Y.shape[0], 2))
    Y_new[np.arange(Y.shape[0]), Y_class] = 1
    Y = Y_new

print(f"Размер входных данных: {X.shape}")
print(f"Размер выходных данных: {Y.shape}")

# 2. Разделение на обучающую (80%) и тестовую (20%) выборки
classes = np.argmax(Y, axis=1)
unique_classes = np.unique(classes)
if len(unique_classes) < 2:
    print("Предупреждение: в данных присутствует только один класс. Stratify отключён.")
    stratify = None
else:
    stratify = classes

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=stratify
)
print(f"Обучающая выборка: {X_train.shape[0]} примеров")
print(f"Тестовая выборка: {X_test.shape[0]} примеров")

# ==========================================
# 3. Реализация нейросети с нуля на NumPy
# ==========================================

class MLP:
    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        # Инициализация весов (метод Xavier/Glorot для сигмоиды)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))
        self.lr = lr

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # защита от переполнения

    def softmax(self, x):
        # стабильный softmax
        shift_x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shift_x)
        return exp_x / (np.sum(exp_x, axis=1, keepdims=True) + 1e-8)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2

    def compute_loss(self, y_pred, y_true):
        n = y_true.shape[0]
        # защита от log(0)
        y_pred = np.clip(y_pred, 1e-8, 1 - 1e-8)
        log_likelihood = -np.log(y_pred[np.arange(n), np.argmax(y_true, axis=1)])
        return np.mean(log_likelihood)

    def backward(self, X, y_true, y_pred):
        n = X.shape[0]
        dy = y_pred - y_true
        self.dW2 = np.dot(self.a1.T, dy) / n
        self.db2 = np.sum(dy, axis=0, keepdims=True) / n
        da1 = np.dot(dy, self.W2.T)
        dz1 = da1 * (self.a1 * (1 - self.a1))
        self.dW1 = np.dot(X.T, dz1) / n
        self.db1 = np.sum(dz1, axis=0, keepdims=True) / n

    def update(self):
        self.W2 -= self.lr * self.dW2
        self.b2 -= self.lr * self.db2
        self.W1 -= self.lr * self.dW1
        self.b1 -= self.lr * self.db1

    def train(self, X, y, epochs=100, verbose=True):
        losses = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.compute_loss(y_pred, y)
            losses.append(loss)
            self.backward(X, y, y_pred)
            self.update()
            if verbose and (epoch % 10 == 0 or epoch == epochs-1):
                print(f"Эпоха {epoch}, потери: {loss:.4f}")
        return losses

# Создание и обучение сети
mlp = MLP(input_size=12, hidden_size=64, output_size=2, lr=0.1)
print("\n--- Начало обучения нейросети (NumPy MLP) ---")
losses = mlp.train(X_train, Y_train, epochs=100)
print("--- Обучение завершено ---")

# 4. Оценка точности на тестовых данных
Y_pred_prob = mlp.forward(X_test)
Y_pred = np.argmax(Y_pred_prob, axis=1)
Y_true = np.argmax(Y_test, axis=1)
accuracy = np.mean(Y_pred == Y_true)
print(f"\nТочность на тестовой выборке: {accuracy*100:.2f}%")

# 5. Визуализация результатов

# График потерь
plt.figure(figsize=(6, 4))
plt.plot(losses)
plt.title('График потерь при обучении (NumPy MLP)')
plt.xlabel('Эпоха')
plt.ylabel('Потери')
plt.grid(True)
plt.show()

# Матрица ошибок
cm = confusion_matrix(Y_true, Y_pred, labels=[0, 1])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Правящая партия', 'Оппозиция'],
            yticklabels=['Правящая партия', 'Оппозиция'])
plt.title('Матрица ошибок на тестовой выборке')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')
plt.show()

# Отчёт о классификации
# Определяем присутствующие классы
present_classes = np.unique(np.concatenate((Y_true, Y_pred)))
precision = precision_score(Y_true, Y_pred, labels=present_classes, average=None, zero_division=0)
recall = recall_score(Y_true, Y_pred, labels=present_classes, average=None, zero_division=0)
f1 = f1_score(Y_true, Y_pred, labels=present_classes, average=None, zero_division=0)
support = [np.sum(Y_true == c) for c in present_classes]

print("\nОтчёт о классификации:")
print(f"{'Класс':<20} {'Точность':<10} {'Полнота':<10} {'F1-мера':<10} {'Поддержка':<10}")
for cls, prec, rec, f, sup in zip(present_classes, precision, recall, f1, support):
    label = "Правящая партия" if cls == 0 else "Оппозиция" if cls == 1 else f"Класс {cls}"
    print(f"{label:<20} {prec:<10.2f} {rec:<10.2f} {f:<10.2f} {sup:<10}")

# Визуализация предсказанных вероятностей для нескольких случайных тестовых примеров
n_examples = min(5, len(X_test))
if n_examples > 0:
    idx = np.random.choice(len(X_test), n_examples, replace=False)
    plt.figure(figsize=(10, 4))
    for i, idx_ex in enumerate(idx):
        plt.subplot(1, n_examples, i+1)
        true_label = Y_true[idx_ex]
        pred_probs = Y_pred_prob[idx_ex]
        plt.bar(['Правящая', 'Оппозиция'], pred_probs, color=['blue', 'orange'])
        plt.title(f'Истинный: {"Правящая" if true_label==0 else "Оппозиция"}')
        plt.ylim(0, 1)
        plt.ylabel('Вероятность')
    plt.tight_layout()
    plt.suptitle('Предсказанные вероятности для случайных тестовых примеров', y=1.05)
    plt.show()