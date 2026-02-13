# Импортируем библиотеку numpy для работы с массивами чисел
import numpy as np
# Импортируем функцию load_model для загрузки сохраненной нейросети
from keras.models import load_model


# Определяем класс IrisClassifier для классификации ирисов
class IrisClassifier:
    # Конструктор класса, вызывается при создании объекта
    def __init__(self, model_path='iris_model.h5'):
        """Инициализация классификатора и загрузка модели"""
        # Загружаем предварительно обученную модель из файла .h5
        self.model = load_model(model_path)
        # Создаем список названий классов ирисов в правильном порядке
        self.class_names = ['Setosa', 'Versicolor', 'Virginica']
    
    # Метод для предсказания класса ириса
    def predict(self, features):
        """
        Предсказание класса ириса
        
        Args:
            features: список из 4 значений [sepal_length, sepal_width, petal_length, petal_width]
        
        Returns:
            название класса ириса
        """
        # Преобразуем список features в массив numpy и меняем форму на (1, 4)
        # reshape(1, -1) означает: 1 строка, количество колонок вычисляется автоматически
        features_array = np.array(features).reshape(1, -1)
        
        # Передаем массив в нейросеть для получения вероятностей
        # verbose=0 отключает вывод информации о процессе
        prediction_proba = self.model.predict(features_array, verbose=0)
        # Находим индекс с максимальной вероятностью (argmax)
        # Например, если [0.1, 0.8, 0.1] -> вернет 1 (индекс второго элемента)
        predicted_class = np.argmax(prediction_proba)
        
        # Возвращаем название класса по индексу
        # 0 -> 'Setosa', 1 -> 'Versicolor', 2 -> 'Virginica'
        return self.class_names[predicted_class]
    
    # Метод для получения вероятностей каждого класса
    def predict_proba(self, features):
        """Получение вероятностей классов"""
        # Преобразуем список в массив numpy формы (1, 4)
        features_array = np.array(features).reshape(1, -1)
        # Получаем вероятности от нейросети
        prediction_proba = self.model.predict(features_array, verbose=0)
        
        # Создаем словарь: ключ - название класса, значение - вероятность
        # prediction_proba[0][i] берет вероятность для i-го класса из первой (и единственной) строки
        # float() преобразует numpy float в обычный Python float
        return {
            self.class_names[i]: float(prediction_proba[0][i])
            for i in range(len(self.class_names))  # Перебираем индексы 0, 1, 2
        }


# Создаем глобальный экземпляр классификатора
# Это делается один раз при запуске приложения
# Все запросы будут использовать один и тот же экземпляр (Singleton паттерн)
classifier = IrisClassifier()