# Детектор сгенерированного текста

Финальная модель объединяет XLM-R и символьный детектор. Для запуска используется Python 3.10. В полной сборке уже есть веса, токенизатор и данные для воспроизведения исследования. Разметка работает без сети. Скрипт использует CUDA при наличии совместимой сборки PyTorch и видеокарты, на остальных машинах использует CPU.

## Запуск

Скачать [полную сборку с весами](https://drive.google.com/file/d/1YOcD1lQP7JyueiBOq1uxavzanOERbmpg/view?usp=sharing), распаковать detector-final.zip и выполнить из папки detector с файлом predict.py.

~~~bash
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
~~~

Каждая строка входного JSONL содержит строковые поля id и text. В выходном CSV сохраняются id в исходном порядке, вероятность генерации score и метка pred. Порог равен 0,43206. Для предыдущих моделей есть параметры --model classic и --model hybrid.

## Обучение и замер времени

Финальная модель обработала 3 000 документов за 1618,38 с = 27 мин  на !внимание! CPU. Поэтому на GPU точно влезет, просто у меня ее нету. Время включает запуск Python, загрузку весов и запись CSV. Пик рабочей памяти процесса составил 1860 МиБ. Для замера использованы публичные документы, выбранные с seed 42.

Дообучение воспроизводится в nlp-bonus-project-finetune.ipynb. Для запуска в Kaggle подключить kaggle-finetune-input.zip как Input, включить GPU и интернет и запустить Save & Run All. В архиве для обучения уже есть подготовленные данные, разбиения и прогнозы классического детектора.

Для повторения замера на 3 000 документах установить requirements-research.txt и выполнить python check_finetune.py. Скрипт использует обычную команду разметки и записывает время с загрузкой весов, число документов и пиковую память процесса в results/finetune_benchmark.json.

## Проверка на примере и на публичной выборке

```bash
python -m pip install -r requirements-research.txt
python predict.py --input data/sample_input.jsonl --output sample_predictions.csv
python -c "import pandas as pd; pd.read_parquet('data/public.parquet')[['id', 'text']].to_json('public.jsonl', orient='records', lines=True, force_ascii=False)"
python predict.py --input public.jsonl --output public_predictions.csv
python evaluate.py --labels data/public.parquet --predictions public_predictions.csv
```

Последняя команда проверяет готовые веса на данных, часть которых использовалась для обучения. Для оценки качества в отчёте используются предсказания по отложенным группам. Их можно пересчитать отдельно.

```bash
python evaluate.py --labels data/public.parquet --predictions results/finetune_oof_predictions.csv
```

Для проверки классической модели есть команда python check.py. Она проверяет формат, длинный и пустой текст, считает время и память и сравнивает предсказания при другом порядке документов. Результат записывается в results/check.json.

## Как повторить исследование

В архиве уже есть корпус, разбиения, исходные пары RAID и снимок FineWeb. Для повторного обучения и расчёта таблиц выполнить команды ниже. Сеть нужна для первой команды с весами двух исследовательских моделей. Версии весов зафиксированы в коде.

```bash
python download_models.py
python splits.py
python neural.py encoder data/public.parquet
python neural.py encoder data/corpus.parquet
python neural.py judge data/public.parquet
python baseline.py
python train.py features
python train.py encoder
python train.py judge
python study.py
python raid.py
python prevalence.py
python plot_share.py
python check.py
```

Для повторного сбора исходных текстов после загрузки исследовательских весов выполнить команды ниже перед разбиением и обучением. Для повторения расчёта используй снимок FineWeb из папки data.

```bash
python collect_m4.py
python variants.py
python raid.py --collect
python collect_cc.py
```

Корпус, исходные промпты, преобразованные тексты и разбиения сохраняются в data. Веса моделей находятся в weights, промежуточные модели и эмбеддинги в research, таблицы и предсказания в results. Фиксированный seed для разбиений и обучения равен 42. Контрольная сумма классических весов и время их прогона записаны в results/check.json.
