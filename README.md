# M4 Monthly: остаточная поправка к классическим прогнозам

> Systematic residual blind spot of simple M4 Monthly baselines and a cheap causal correction (dev-tuned, frozen test, paired 99% CIs)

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

**Result:** the correction improves SNaive (OWA 1.14645 → 0.99458), but worsens
OWA over Naive2, Theta and Comb. In particular, Theta's small MASE gain does
not offset its sMAPE loss on the locked test.

## Официальный тест: все 48 000 серий

| Бейзлайн | sMAPE: исходный → поправка | MASE: исходный → поправка | OWA: исходный → поправка | Место по Monthly, исходное → с поправкой |
| --- | ---: | ---: | ---: | ---: |
| SNaive | 15,98828 → 14,71588 | 1,25972 → 1,03052 | 1,14645 → 0,99458 | 42 → 35 |
| Naive2 | 14,42683 → 14,83707 | 1,06336 → 1,04150 | 1,00000 → 1,00394 | 35 → 35 |
| Theta | 13,00226 → 13,26101 | 0,96953 → 0,96571 | 0,90651 → 0,91368 | 17 → 18 |
| Comb | 13,43397 → 14,01151 | 0,96625 → 0,98149 | 0,91993 → 0,94711 | 20 → 29 |

Парные 99%-е ДИ для разницы «поправка минус исходный»:

| Бейзлайн | Δ sMAPE [99% ДИ] | Δ MASE [99% ДИ] | Δ OWA [99% ДИ] | Доля улучшившихся: sMAPE / MASE / вклад в OWA |
| --- | --- | --- | --- | ---: |
| SNaive | −1,27240 [−1,37366; −1,16932] | −0,22920 [−0,23605; −0,22238] | −0,15187 [−0,15812; −0,14558] | 64,65% / 64,26% / 64,53% |
| Naive2 | +0,41024 [+0,35559; +0,46506] | −0,02186 [−0,02494; −0,01881] | +0,00394 [+0,00093; +0,00693] | 50,01% / 49,77% / 49,85% |
| Theta | +0,25874 [+0,22537; +0,29124] | −0,00382 [−0,00550; −0,00221] | +0,00717 [+0,00543; +0,00885] | 48,13% / 47,86% / 48,02% |
| Comb | +0,57755 [+0,53531; +0,61915] | +0,01524 [+0,01358; +0,01684] | +0,02718 [+0,02515; +0,02922] | 46,87% / 46,57% / 46,73% |

Для всех четырёх исходных методов воспроизведены числа [официальной таблицы
Monthly][m4-ranks]. В частности, Naive2: **14,427 / 1,063 / 1,00000**;
Theta: **13,002 / 0,970 / 0,90687** (sMAPE / MASE / OWA). XLSX считает OWA
из уже округлённых до 3 знаков sMAPE и MASE; при том же округлении OWA совпадает.
Места выше — гипотетические: каждый вариант отдельно вставлен в таблицу из
49 конкурсных заявок по её точности. Лидер Monthly — S. Smyl (OWA **0,83606**);
ни один из вариантов с поправкой не достигает этого результата.

На dev по OWA поправка улучшила все четыре бейзлайна. На официальном тесте
выигрыш остался только у SNaive. Небольшое снижение MASE у Theta не
компенсирует ухудшение sMAPE — оснований рекомендовать эту поправку поверх
Theta нет. Это результат для M4 Monthly, не общий вывод о ridge-поправках.

[Полные оценки и доли ничьих](results/m4-test.json) ·
[Сверка и места](results/m4-leaderboard.json) ·
[Черновик issue](ISSUE_DRAFT.md)

**Продолжение:** [fev-bench / ERCOT 1D](fev_ercot/README.md) проверяет тот же
подход для вероятностных прогнозов Seasonal Naive, AutoETS и AutoTheta.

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
  Прогноз с поправкой ограничивается снизу нулём.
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
  Манифест закоммичен в `9684945` до открытия теста; SHA-256:
  `8c55d3551e28bd55d6648252d59a06101aca607d420f45b89b177b8b55db7cee`.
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
python m4_leaderboard.py --test-results data/repro-m4/m4-test.json --output data/repro-m4/m4-leaderboard.json
```

Воспроизведение создаёт новый манифест с новым временем фиксации. Финальный
запуск не изменяет параметры и не перезаписывает результат. Данные и прогнозы
не добавляются в git.

[m4-r]: https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Benchmarks%20and%20Evaluation.R
[m4-ranks]: https://github.com/Mcompetitions/M4-methods/blob/6c1067e5a57161249b17289a565178dc7a3fb3ca/Evaluation%20and%20Ranks.xlsx
