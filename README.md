# M4 Monthly: остаточная поправка к классическим прогнозам

Сезонный наивный прогноз повторяет последний сезон и не учитывает тренд. Мы
проверяем более строгую гипотезу: даёт ли та же дешёвая поправка выигрыш, когда
бейзлайн уже моделирует тренд (Theta и Comb) или предварительно корректирует
сезонность (Naive2). [Первичный скрининг трёх бенчмарков](SCREENING.md) не
использовал официальные тесты.

**In English.** This is a locked-holdout experiment on 48,000 M4 Monthly series.
We test the same horizon-wise ridge residual model over SNaive, Naive2, Theta
and Comb using only past observations at each origin. The final 18 train points
are the only hyperparameter selection data. A frozen manifest authenticates the
forecasts and configuration before test access. Results use official sMAPE,
MASE and Naive2-relative OWA.

## Протокол / Protocol

- **Бейзлайны.** Воспроизведены по [официальному R-скрипту M4][m4-r] с
  `forecast` 8.2. Comb — среднее SES, Holt и damped Holt после той же
  проверки сезонности. Отдельный автоматический ETS не запускался.
- **Признаки.** Более ранний годовой тренд, среднее годовое изменение за
  последние три месяца, годовое изменение в той же фазе сезона и
  отклонение последней годовой разницы от трёх предыдущих. Масштабирование —
  только по истории на срезе, в единицах знаменателя MASE. Для каждого
  горизонта свой набор ridge-коэффициентов. Признаки и учебные остатки
  ограничены по модулю соответственно 4 и 6 после масштабирования.
- **Train/dev.** Для серии длины `n` обучаем кандидатов на срезах `n−54` и
  `n−36`, если до среза есть 36 наблюдений и ненулевой масштаб.
  Выбираем минимальный OWA на dev `[n−18,n)`; вариант без поправки
  побеждает при равенстве. С фиксированными параметрами дообучаем поправку
  на всех доступных примерах с трёх срезов в полном train, включая
  `n−18`. Бейзлайн и признаки финального прогноза используют историю
  `[:n]`. Срезы хронологические внутри каждой серии; история одной серии
  не служит признаком другой.
- **Заморозка.** `results/m4-freeze.json` сохраняет параметры, коэффициенты,
  все dev-результаты и хеши исходников, train и финальных прогнозов.
  `results/m4-freeze.sha256` фиксирует манифест. Test-запуск проверяет SHA-256
  и атомарно ставит отметку доступа до скачивания меток.
- **Оценка.** OWA считается по средним sMAPE и MASE с *неисправленным*
  Naive2 в знаменателе. Дельта — поправка минус исходный прогноз
  (отрицательное значение лучше). Парный процентильный 99% ДИ строится
  из 9 999 бутстрэп-выборок серий с пересчётом обоих знаменателей OWA.
  Для доли улучшившихся серий используется строгое неравенство; для вклада
  серии в OWA знаменатели — фиксированные средние Naive2 по всем сериям,
  а не индивидуальная ошибка Naive2. ДИ точечные, предполагают независимость серий.

## Воспроизведение / Reproduction

Нужны Python 3.10+, R (проверено на 4.1.2) и `forecast` 8.2.
Зависимости для сборки на Ubuntu можно установить пакетами
`r-base-dev r-cran-forecast`. Более новая версия пакета из дистрибутива
не заменяет 8.2:

```sh
python -m pip install -r requirements.txt
mkdir -p data/r-library
curl -fL https://cran.r-project.org/src/contrib/Archive/forecast/forecast_8.2.tar.gz -o data/forecast_8.2.tar.gz
R CMD INSTALL --library=data/r-library data/forecast_8.2.tar.gz
export R_LIBS_USER="$PWD/data/r-library"
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v

python m4_experiment.py prepare --run-dir data/repro-m4 --manifest-dir data/repro-m4 --workers 4
(cd data/repro-m4 && sha256sum --check m4-freeze.sha256)
python m4_experiment.py test --run-dir data/repro-m4 --manifest-dir data/repro-m4 --output data/repro-m4/m4-test.json
```

Воспроизведение создаёт новый манифест с новым временем фиксации. Финальный
запуск не изменяет параметры и не перезаписывает результат. Данные и прогнозы
не добавляются в git.

[m4-r]: https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Benchmarks%20and%20Evaluation.R
