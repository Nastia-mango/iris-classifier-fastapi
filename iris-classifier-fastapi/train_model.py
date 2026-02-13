# Шаг 1: Импорт необходимых библиотек и классов
import numpy as np  # Импорт библиотеки NumPy для работы с массивами и математических операций
import matplotlib.pyplot as plt  # Импорт библиотеки Matplotlib для создания графиков
from sklearn.datasets import load_iris  # Импорт функции для загрузки датасета Iris
from sklearn.model_selection import train_test_split  # Импорт функции для разделения данных
from sklearn.metrics import mean_squared_error, confusion_matrix, classification_report  # Импорт метрик оценки
import seaborn as sns  # Импорт библиотеки Seaborn для улучшенной визуализации
from keras.models import Sequential  # Импорт класса Sequential для создания модели
from keras.layers import Dense  # Импорт класса Dense для создания слоев
from keras.optimizers import Adam  # Импорт оптимизатора Adam

# Шаг 2: Импортировать датасет
iris = load_iris()  # Загрузка датасета Iris из sklearn
X = iris.data  # Сохранение признаков в переменную X
y = iris.target  # Сохранение целевых меток в переменную y

# Шаг 3: Разделить датасет на входные и целевые данные (уже сделано)
# Шаг 4: Разделить данные на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(  # Разделение данных на обучающие и тестовые
    X, y, test_size=0.2, random_state=42, stratify=y  # Параметры: 20% тестовых данных, seed=42, стратификация
)

# Шаг 5: Определить функцию ошибки (будет указана при компиляции)
# Шаг 6: Создать нейронную сеть
model = Sequential()  # Создание последовательной модели
model.add(Dense(16, input_shape=(4,), activation='relu'))  # Добавление входного слоя с 16 нейронами
model.add(Dense(16, activation='relu'))  # Добавление скрытого слоя с 16 нейронами
model.add(Dense(3, activation='softmax'))  # Добавление выходного слоя с 3 нейронами (3 класса)

# Компилируем модель
model.compile(  # Настройка процесса обучения
    optimizer=Adam(learning_rate=0.001),  # Использование оптимизатора Adam
    loss='sparse_categorical_crossentropy',  # Функция потерь для классификации
    metrics=['accuracy']  # Метрика для отслеживания - точность
)

# Шаг 7: Обучить модель
history = model.fit(  # Обучение модели (scikit-learn)
    X_train, y_train,  # Обучающие данные
    epochs=100,  # Количество эпох
    batch_size=8,  # Размер батча
    validation_split=0.2,  # 20% данных для валидации
    verbose=1  # Вывод информации об обучении
)

# Шаг 8: Проверить качество модели на тестовой выборке
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)  # Оценка модели на тестовых данных
print(f"Test Loss: {loss:.4f}")  # Вывод значения потерь
print(f"Test Accuracy: {accuracy:.4f}")  # Вывод точности

# Шаг 9: Провести оценку прогнозирования
y_pred_proba = model.predict(X_test)  # Получение предсказаний вероятностей
y_pred_classes = np.argmax(y_pred_proba, axis=1)  # Преобразование вероятностей в классы
mse = mean_squared_error(y_test, y_pred_classes)  # Вычисление MSE
print(f"Mean Squared Error: {mse:.4f}")  # Вывод MSE

# Более подходящие метрики для классификации:
print("\nClassification Report:")  # Заголовок отчета
print(classification_report(y_test, y_pred_classes, target_names=iris.target_names))  # Подробный отчет

# Шаг 10: Визуализация данных
# 1. Визуализация истории обучения
plt.figure(figsize=(12, 4))  # Создание фигуры размером 12x4

plt.subplot(1, 2, 1)  # Создание первого подграфика
plt.plot(history.history['accuracy'], label='Train Accuracy')  # График точности обучения
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')  # График точности валидации
plt.title('Model Accuracy')  # Заголовок графика
plt.xlabel('Epoch')  # Подпись оси X
plt.ylabel('Accuracy')  # Подпись оси Y
plt.legend()  # Добавление легенды
plt.grid(True)  # Включение сетки

plt.subplot(1, 2, 2)  # Создание второго подграфика
plt.plot(history.history['loss'], label='Train Loss')  # График потерь обучения
plt.plot(history.history['val_loss'], label='Validation Loss')  # График потерь валидации
plt.title('Model Loss')  # Заголовок графика
plt.xlabel('Epoch')  # Подпись оси X
plt.ylabel('Loss')  # Подпись оси Y
plt.legend()  # Добавление легенды
plt.grid(True)  # Включение сетки

plt.tight_layout()  # Автоматическая настройка отступов
plt.show()  # Отображение графиков

# 2. Матрица ошибок (confusion matrix)
cm = confusion_matrix(y_test, y_pred_classes)  # Вычисление матрицы ошибок
plt.figure(figsize=(8, 6))  # Создание новой фигуры
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  # Создание тепловой карты
            xticklabels=iris.target_names,  # Подписи по оси X
            yticklabels=iris.target_names)  # Подписи по оси Y
plt.title('Confusion Matrix')  # Заголовок
plt.ylabel('True Label')  # Подпись оси Y
plt.xlabel('Predicted Label')  # Подпись оси X
plt.show()  # Отображение графика

# 3. Визуализация распределения признаков
plt.figure(figsize=(12, 8))  # Создание фигуры
for i in range(4):  # Цикл по 4 признакам
    plt.subplot(2, 2, i + 1)  # Создание подграфика
    for target in range(3):  # Цикл по 3 классам
        plt.hist(X[y == target, i], alpha=0.7, label=iris.target_names[target])  # Гистограмма
    plt.xlabel(iris.feature_names[i])  # Подпись оси X
    plt.ylabel('Frequency')  # Подпись оси Y
    plt.legend()  # Добавление легенды
    plt.grid(True, alpha=0.3)  # Включение сетки
plt.suptitle('Feature Distributions by Class')  # Общий заголовок
plt.tight_layout()  # Настройка отступов
plt.show()  # Отображение графиков

# 4. Визуализация предсказаний vs фактические значения
plt.figure(figsize=(10, 6))  # Создание фигуры
plt.scatter(range(len(y_test)), y_test, alpha=0.7, label='True', s=100)  # Истинные значения
plt.scatter(range(len(y_pred_classes)), y_pred_classes, alpha=0.7,  # Предсказанные значения
            label='Predicted', marker='x', s=100)
plt.xlabel('Sample Index')  # Подпись оси X
plt.ylabel('Class')  # Подпись оси Y
plt.title('True vs Predicted Classes')  # Заголовок
plt.legend()  # Добавление легенды
plt.grid(True, alpha=0.3)  # Включение сетки
plt.show()  # Отображение графика

# Дополнительно: Вывод информации о модели
print("\n" + "=" * 50)  # Разделительная линия
print("Model Summary:")  # Заголовок
print("=" * 50)  # Разделительная линия
model.summary()  # Вывод сводки модели
print(f"\nNumber of training samples: {len(X_train)}")  # Количество обучающих примеров
print(f"Number of testing samples: {len(X_test)}")  # Количество тестовых примеров
print(f"Input shape: {X.shape[1]} features")  # Размерность входа
print(f"Number of classes: {len(np.unique(y))}")  # Количество классов

# Сохранение модели
model.save('iris_model.h5')
print("Модель сохранена в файл 'iris_model.h5'")