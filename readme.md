# Курс MLOps
Это учебный проект, направленный на создание модели машинного обучения для прогнозирования цен на жилье. 
Папка с [лекциями курса](https://drive.google.com/drive/folders/1HsI7IYoc-BrBrA6SRhxm1tzyCLtwnKht?usp=sharing).  
Модель использует различные характеристики объектов недвижимости для предсказания их рыночной стоимости.

## Защита семинаров

Отчет по семинарам сдается в личной беседе.  
Сделайте форк репозитория или заведите свой. 
Под каждую тему заводите отдельную ветку, merge в main через pull request. 
Ветки после PR не удалять! 
После прохождения курса ваш репо помимо main должен содержать следующие dev ветки: 
1. Разработка дизайн документа
2. Внедрение DVC
3. Внедрение MLflow
4. Внедрение дашборда мониторинга, CI/CD github actions
5. Внедрение чата Haystack + Ollama


### Архитектура сервиса 
![](img/arch.png)


### Как запустить

#### Локальные данные и DVC

DVC уже инициализирован. Хранилище `local` находится в папке `mlops-dvc-remote` рядом с репозиторием. В Git хранится указатель `data.dvc`, а файлы XLSX хранятся в DVC.

Две версии подготовлены из присланного архива Домклик: первая содержит два файла XLSX, вторая — все пять. Для каждой версии выполнены `dvc push -r local data.dvc` и `dvc pull -r local data.dvc` из отдельной копии без кэша. Контрольные суммы восстановленных файлов совпали с архивом.

```powershell
git log --oneline -- data.dvc
dvc pull -r local data.dvc
dvc repro preprocess
dvc status preprocess
```

Для проверки предыдущей версии откройте соответствующий коммит из истории `data.dvc` и повторите `dvc pull -r local data.dvc`. Для подготовки московских данных из семинара 2 укажите `data_dir: data` в `params.yaml`. Учебный набор можно подготовить командой `dvc repro demo` и выбрать через `data_dir: demo-data`.

1. Клонируйте ветку семинара 3 рядом с папкой `mlops-dvc-remote`.
```bash
git clone --branch sem3-mlflow https://github.com/marasirf-sys/mlops.git
```

2. Создайте окружение Python в PowerShell и установите зависимости.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### Семинар 3. Эксперимент в MLflow

Для семинара 3 используем 780 объявлений о продаже вторичных квартир в Орле из отдельной выгрузки `oryol.csv`. Версия записана в `oryol-csv-data.dvc`. Для воспроизведения этого эксперимента в ветке семинара 5 укажите `data_dir: oryol-csv-data` в `params.yaml`.

В первой консоли PowerShell из корня проекта запустите [MLflow UI](http://127.0.0.1:5000).

```powershell
New-Item -ItemType Directory -Force .local | Out-Null
$env:MLFLOW_DISABLE_TELEMETRY = "true"
.\.venv\Scripts\mlflow.exe ui --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///.local/mlflow.db --artifacts-destination .local/mlartifacts
```

Во второй консоли подготовьте признаки, обучите модель и запустите [Flask](http://127.0.0.1:5500).

```powershell
$env:Path = "$(Resolve-Path .venv/Scripts);$env:Path"
dvc pull -r local oryol-csv-data.dvc
dvc repro preprocess
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:MLFLOW_DISABLE_TELEMETRY = "true"
python train.py --dataset-name oryol-csv-secondary-2026-12-12
python service/app.py -m mlflow_champion
```

В эксперименте `domclick_price_regression` откройте запуск `oryol-csv-secondary-2026-12-12-log_area_ridge_1`. На отложенных объявлениях средняя абсолютная ошибка составила 788 тыс. ₽ у Ridge, 1,65 млн ₽ у прогноза по медиане и 4,58 млн ₽ у постоянного прогноза в 10 млн ₽. Адреса домов распределены между обучающей и отложенной выборками без пересечения. В MLflow видны параметры, метрики, файл с отложенными предсказаниями и модель `LinReg` с псевдонимом `champion`. Во Flask можно проверить прогноз по четырём полям формы.

#### Семинар 4. Мониторинг и CI

Отправьте прогноз через [форму](http://127.0.0.1:5500/), затем откройте [дашборд](http://127.0.0.1:5500/dashboard). В SQLite сохраняются параметры запроса, цена, статус и время обработки. На дашборде можно показать новый прогноз, HTTP-статус, долю ответов 5xx и 95-й процентиль времени обработки.

При отправке изменений в `sem4-monitoring-ci` GitHub Actions запускает Ruff и pytest. Результаты можно открыть на [странице проверок](https://github.com/marasirf-sys/mlops/actions?query=branch%3Asem4-monitoring-ci). Проверки также настроены для основной ветки и запросов на слияние в неё.

Чтобы добавить новую модель, объявите функцию `def my_model(X): ...` в `service/predict.py`
и зарегистрируйте её в словаре `MODELS` — после этого её можно выбрать через `-m` / `MODEL_NAME`.

## Сбор данных
Для сбора данных используем [Instant data scraper](https://chromewebstore.google.com/detail/instant-data-scraper/ofaokhiedipichpaobibbnahnkdoiiah?pli=1)


### Признаки
Используемые данные включают следующие характеристики:
* Площадь жилья
* Количество комнат
* Этаж квартиры
* Этажей в доме

### Семинар 5. RAG-чат по описаниям объявлений

Запустите локальную Ollama на порту 11434 и загрузите две модели.

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:0.5b
```

Для проверки семинара в `params.yaml` по умолчанию выбран учебный набор из 180 записей. У 18 из них есть описания. После запуска Ollama выполните команды в PowerShell.

```powershell
$env:Path = "$(Resolve-Path .venv/Scripts);$env:Path"
$env:HAYSTACK_TELEMETRY_ENABLED = "false"
dvc repro preprocess descriptions
python service/app.py -m baseline_const
```

Откройте [чат во Flask](http://127.0.0.1:5500) и введите токен из `.env` или `.env.example`. Этап `descriptions` запускает `extract_descriptions.py`. Импорт векторизует описания через `nomic-embed-text` и записывает объявления и векторы в `features/listings.db`. На запрос чат вычисляет вектор вопроса, выбирает топ-K по косинусному сходству в Haystack и передаёт найденные описания в Ollama. Значение `RAG_TOP_K` по умолчанию равно 3.

Для московских XLSX восстановите `data.dvc` и укажите `data_dir: data`. Для CSV по Орлу восстановите `oryol-csv-data.dvc` и укажите `data_dir: oryol-csv-data`. После смены выгрузки или модели эмбеддингов выполните `dvc repro -f descriptions`.


## Содержание курса

### Тема 1. Введение в MLOps
* Введение в MLOps
* Бизнес анализ
* Дизайн документ

### Тема 2 Data Ops
* Форматы и модели данных
* Настройка конвеера сбора данных
* Отбор и разметка данных. Несбалансированные выборки
* Аугментация данных
* Предварительная обработка  признаков

### Тема 3 Model Ops

* Разделение выборки и утечка данных
* Постановка задачи ML
* Виды моделей ML и рекомендации по выбору
* Выбор функции потерь
* Ансамбли моделей
* Разработка, трекинг и логирование
* Mlflow: сценарии, архитектура, альтернативы
* Auto ML
* Распределенное обучение
* Офлайн оценка
* Оценка подмножеств (срезов) данных

### Тема 4 Dev Ops
* Разработка моделей предиктивной аналитики и оценка метрик
* Внедрение моделей в бизнес
* Инфраструктура инференса моделей


### Тема 5 LLM Ops

* Модель, промпты и данные
* RAG и оценка качества
* Развертывание и мониторинг

## Лицензирование
Этот проект распространяется под лицензией MIT. 
Смотрите файл LICENSE для деталей.

## Контакты
Для вопросов и предложений обращайтесь:
* Email: ailabintsev@fa.ru
