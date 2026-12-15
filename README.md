# Прогноз оттока клиентов в Apache Spark

**Лабораторная работа № 5 · Михеева Анжелика Игоревна · ИУ6-55Б**

[Полный отчёт](Mikheeva_Anzhelika/report.md) · [Результаты запуска](Mikheeva_Anzhelika/metrics.json) · [Папка с кодом и снимками](Mikheeva_Anzhelika/)

**Spark UI:** [чтение данных](Mikheeva_Anzhelika/img/input.png) · [обучение дерева](Mikheeva_Anzhelika/img/training.png) · [DAG сохранения модели](Mikheeva_Anzhelika/img/dag.png) · [список стадий](Mikheeva_Anzhelika/img/stages.png) · [последняя стадия](Mikheeva_Anzhelika/img/last_stage.png)

По тарифу, сроку обслуживания, сумме платежей, типу договора и способу оплаты я оценила риск ухода клиента. Для этого собрала конвейер Spark ML с градиентным бустингом и сравнила две глубины деревьев на одинаковых разбиениях данных.

## Что показал эксперимент

В обучающей выборке было 100 000 клиентов, из них 26 489 ушли. Оказалось, что у всех ушедших заполнено поле `SupportInteractions`, а у всех оставшихся оно пустое. Второй подсказкой оказалась разница между `AvgMonthlyCharge` и тарифом. Оба подозрительных поля я исключила до обучения.

Чтобы проверить, насколько модель зависит от этих подсказок, я провела отдельный опыт на 19 925 клиентах с известными ответами. После замены двух полей у модели с утечками средняя точность (AP) упала с 1,0000 до 0,2796. У модели без утечек она осталась равной 0,5179. Подробности опыта и результаты на разных выборках приведены в [разделах 2–4 отчёта](Mikheeva_Anzhelika/report.md).

| Показатель | Результат |
|:---|---:|
| Средняя PR-AUC на трёх фолдах, глубина 3 | **0,5212** |
| Средняя PR-AUC на трёх фолдах, глубина 5 | 0,5194 |
| Число деревьев в итоговой модели | 20 |
| Время по таймеру `train.py` до и после оптимизации | 53,8 → 39,7 с |
| Число прогнозов для `holdout` и `holdout_shifted` | 20 000 и 15 000 |

В каждом из трёх фолдов я проверила два варианта глубины. После шести обучений для сравнения параметров лучший вариант ещё раз обучила на всём наборе. В отдельном запуске без паузы на просмотр Spark UI весь процесс `train.py` занял 41,6 с при лимите 15 минут. Сюда входят запуск Python и завершение Spark. Прогнозы на двух контрольных выборках я получила отдельно с помощью `predict.py`.

## Как воспроизвести результат

В папке [Mikheeva_Anzhelika](Mikheeva_Anzhelika/) находятся все пять файлов задания и снимки Spark UI. [Подготовка признаков](Mikheeva_Anzhelika/fe.py) общая для [обучения](Mikheeva_Anzhelika/train.py) и [прогноза](Mikheeva_Anzhelika/predict.py).

Для запуска я использовала Linux, Python 3.12 и OpenJDK 21. Исходные данные в репозиторий не входят. Для воспроизведения нужны три файла из задания в каталоге `Mikheeva_Anzhelika/data/`: `train.parquet`, `holdout.parquet` и `holdout_shifted.parquet`.

Команды из корня репозитория:

```bash
cd Mikheeva_Anzhelika
python -m pip install pyspark==4.0.1 scikit-learn==1.8.0
python train.py --train data/train.parquet --out model/
python predict.py --model model/ --input data/holdout.parquet --out preds.parquet
python predict.py --model model/ --input data/holdout_shifted.parquet --out preds_shifted.parquet
```

В каждом прогнозе три поля: идентификатор клиента `id`, класс `prediction` и оценка вероятности ухода `probability`. В выданных проверочных файлах нет ответов `Churn`, поэтому внешние PR-AUC и ROC-AUC в `metrics.json` равны `null`. При наличии в `data/` файлов `holdout_labels.parquet` и `holdout_shifted_labels.parquet` со столбцами `id` и `Churn` программа рассчитает эти метрики автоматически.

Дополнительные команды для проверки утечек, сравнения времени и просмотра Spark UI находятся в конце [отчёта](Mikheeva_Anzhelika/report.md).
