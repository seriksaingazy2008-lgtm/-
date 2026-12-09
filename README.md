# 🏘️ Оценка стоимости жилья (PyTorch + Streamlit)

Веб-приложение и ноутбук: нейросеть на PyTorch предсказывает медианную стоимость жилья в районе (датасет California Housing).

## 🌐 Открыть онлайн

**https://85k3fhqlxj6x6s6mwxgfd4.streamlit.app/**

Если страница «спит», нажмите *Yes, get this app back up* и подождите 1–2 минуты. Зарегистрируйтесь во вкладке «Регистрация» и войдите.

## 📓 Ноутбук

`housing_colab.ipynb`: те же расчёты шаг за шагом, открывается в Google Colab (*Среда выполнения → Выполнить все*).

## 💻 Запуск на своём компьютере

Нужен Python 3.10–3.12 и интернет.

- Windows: дважды щёлкнуть `run.bat`
- macOS: дважды щёлкнуть `run.command`
- Linux: `./run.sh`

Или вручную:

```
pip install -r requirements.txt
streamlit run app.py
```

Откроется `http://localhost:8501`.

## Файлы

| Файл | Назначение |
|---|---|
| `app.py` | приложение Streamlit |
| `requirements.txt` | библиотеки |
| `housing_colab.ipynb` | ноутбук для Colab |
| `launcher.py`, `run.bat`, `run.command`, `run.sh` | автозапуск одним кликом (если загружены) |
