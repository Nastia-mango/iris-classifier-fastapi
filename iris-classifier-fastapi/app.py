# Импортируем класс FastAPI для создания веб-приложения
from fastapi import FastAPI, Request, Form
# Импортируем класс для отправки HTML-ответов
from fastapi.responses import HTMLResponse
# Импортируем uvicorn - сервер для запуска приложения
import uvicorn
# Импортируем наш классификатор из файла model.py
from model import classifier
# Импортируем os для работы с файловой системой
import os

# Создание экземпляра FastAPI
app = FastAPI(title="Iris Flower Classifier")

# Декоратор, указывающий что функция обрабатывает GET-запросы на главную страницу "/"
@app.get("/", response_class=HTMLResponse)
# Объявляем асинхронную функцию для отображения главной страницы
async def read_root():
    """Отображение главной страницы с формой"""
    # Открываем файл index.html из папки templates для чтения
    with open("templates/index.html", "r", encoding="utf-8") as f:
        # Читаем все содержимое файла в переменную html_content
        html_content = f.read()
        # Возвращаем HTML-ответ с содержимым страницы
    return HTMLResponse(content=html_content)

# Декоратор для обработки POST-запросов на адрес "/predict"
@app.post("/predict", response_class=HTMLResponse)
# Объявляем асинхронную функцию для предсказания
async def predict_iris(
    # Request содержит информацию о HTTP-запросе
        request: Request,
        sepal_length: float = Form(...),# Извлекаем из формы длину чашелистика, преобразуем в float
        sepal_width: float = Form(...),# Извлекаем из формы ширину чашелистика, преобразуем в float
        petal_length: float = Form(...), # Извлекаем из формы длину лепестка, преобразуем в float
        petal_width: float = Form(...)# Извлекаем из формы ширину лепестка, преобразуем в float
):
    """Обработка данных формы и предсказание"""

    # Создаем список features из 4 полученных параметров
    features = [sepal_length, sepal_width, petal_length, petal_width]

    # Вызываем метод predict у классификатора, получаем название вид
    predicted_class = classifier.predict(features)

    # Вызываем метод predict_proba, получаем вероятности для каждого класса
    probabilities = classifier.predict_proba(features)

    # Формируем строку с вероятностями: перебираем словарь, умножаем на 100, добавляем %
    proba_text = " | ".join([f"{name}: {prob * 100:.1f}%" for name, prob in probabilities.items()])

     # Открываем HTML файл для чтения
    with open("templates/index.html", "r", encoding="utf-8") as f:
        html_content = f.read() # Читаем содержимое страницы

    # Заменяем плейсхолдер {{result}} на название предсказанного класса в теге <strong>
    html_content = html_content.replace("{{result}}", f"<strong>{predicted_class}</strong>")
    # Заменяем плейсхолдер {{probabilities}} на строку с вероятностями
    html_content = html_content.replace("{{probabilities}}", proba_text)
    # Заменяем значение в поле sepal_length на введенное пользователем
    html_content = html_content.replace('value="{{sepal_length}}">', f'value="{sepal_length}">')
   # Заменяем значение в поле sepal_width на введенное пользователем
    html_content = html_content.replace('value="{{sepal_width}}">', f'value="{sepal_width}">')
    # Заменяем значение в поле petal_length на введенное пользователем
    html_content = html_content.replace('value="{{petal_length}}">', f'value="{petal_length}">')
    # Заменяем значение в поле petal_width на введенное пользователем
    html_content = html_content.replace('value="{{petal_width}}">', f'value="{petal_width}">')

    return HTMLResponse(content=html_content)# Возвращаем обновленный HTML с результатами

# Декоратор для обработки GET-запросов на адрес "/reset"
@app.get("/reset", response_class=HTMLResponse)
# Асинхронная функция для сброса формы
async def reset_form():
    """Сброс формы к исходному состоянию"""
    with open("templates/index.html", "r", encoding="utf-8") as f: # Открываем HTML файл для чтения
        html_content = f.read()# Читаем содержимое страницы

    # Удаляем результат предсказания (заменяем на пустую строку)
    html_content = html_content.replace("{{result}}", "")
   # Удаляем вероятности (заменяем на пустую строку)
    html_content = html_content.replace("{{probabilities}}", "")
    # Очищаем поле sepal_length, устанавливаем placeholder и пустое значение
    html_content = html_content.replace('value="{{sepal_length}}">', 'placeholder="5.1" value="">')
    # Очищаем поле sepal_width, устанавливаем placeholder и пустое значение
    html_content = html_content.replace('value="{{sepal_width}}">', 'placeholder="3.5" value="">')
    # Очищаем поле petal_length, устанавливаем placeholder и пустое значение
    html_content = html_content.replace('value="{{petal_length}}">', 'placeholder="1.4" value="">')
    # Очищаем поле petal_width, устанавливаем placeholder и пустое значение
    html_content = html_content.replace('value="{{petal_width}}">', 'placeholder="0.2" value="">')

    return HTMLResponse(content=html_content) # Возвращаем HTML с пустой формой

# Проверяем, запущен ли файл напрямую (не импортирован)
if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
 # Запускаем сервер uvicorn с нашим приложением
 # Экземпляр FastAPI приложения
 # Хост - localhost
 # Порт - 8000