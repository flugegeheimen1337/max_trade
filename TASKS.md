# Задачи

Статусы stage 1 сверены с прогонами на ПК.

## Stage 1

- [x] Зафиксировать Freqtrade `2026.10` и структуру репозитория.
- [x] Собрать spot dry-run конфиг на BTC/USDT и ETH/USDT, 15m, 1000 USDT. Биржа по умолчанию Bybit, запасная OKX.
- [x] Блокировать `dry_run=false`, фьючерсы, шорты, ключи биржи и API наружу.
- [x] Добавить базовую стратегию `BaselineTrendStrategy` как пробу движка.
- [x] Добавить оператор `labctl`: init, download, validate, backtest, verify, up, start, pause, stop, down.
- [x] Проверять дырки, дубликаты и битые OHLC без заполнения пропусков.
- [x] Сравнивать два архива бэктеста без полей времени запуска.
- [x] Прогнать unit-тесты в среде сборки. `python3 -m pytest`: 15 passed, Python 3.12.3. Это проверки конфига, ряда и сравнения архивов, без рыночных данных.
- [x] Скачать реальные свечи на ПК: `./scripts/lab.sh download`.
- [x] Выполнить первый бэктест и повторный прогон: `./scripts/lab.sh verify` дал `matched: true`, 98 сделок.
- [x] Запустить spot dry-run после совпавших прогонов: `./scripts/lab.sh up`, затем `./scripts/lab.sh start`.

## Futures research, итерация 1

Только бэктест, исторические данные и бумажные расчёты. Конфиги фьючерсов не проходят в режим торговли: entrypoint пускает их только в download-data и backtesting, preflight требует `dry_run=true` и isolated.

- [x] Конфиг исследования `configs/futures_research.json` и база `configs/config.futures-research.json`.
- [x] Проверить 30 кандидатов USDT-M на Bybit: `./scripts/futures.sh universe`.
- [x] Первая волна из 14 ликвидных контрактов. Отбор по сегодняшней ликвидности, поэтому все результаты помечены LIMITED_VALIDATION.
- [x] Свечи 15m, 1h, 4h, mark и funding с 2023-01-01: `./scripts/futures.sh download`.
- [x] Часовой открытый интерес: `./scripts/futures.sh open-interest`.
- [x] Шесть long/short стратегий в `strategies/futures`.
- [x] Скрининг development-окна: `./scripts/futures.sh screen`.
- [x] Событийное исследование паттернов: `./scripts/futures.sh events`.
- [x] Свечи 5m и скрининг 5m.

## Futures research, итерация 2

- [x] Протокол отбора до прогонов: `docs/futures-iteration-2-protocol.md`.
- [x] Данные по 28 листингованным кандидатам: `./scripts/futures.sh download --set listed --timeframes 1h 4h`, `./scripts/futures.sh open-interest --set listed`.
- [x] Набор монет по датам: `./scripts/futures.sh pit-universe`, прогоны `screen --universe pit`.
- [x] Стратегии на funding, OI и кросс-секционном моментуме.
- [x] Отчёт: `docs/futures-iteration-2.md`. Кандидатов в validation по протоколу нет.
- [x] Итерация 3: протокол и сетка FtOiBreakout 4h. Гипотеза закрыта, отчёт `docs/futures-iteration-3-4.md`.
- [x] Итерация 4: фильтр режима BTC. Гипотеза закрыта.
- [x] Итерация 5: история с 2020, ранний период 2021–2022, скан сигналов: `./scripts/futures.sh download --set listed --timeframes 1h 4h 15m --timerange 20200301-20230102 --prepend`, `./scripts/futures.sh scan`. Отчёт `docs/futures-iteration-5.md`, торгуемых кандидатов нет.
- [x] Итерация 6: портфельные гипотезы (funding carry, недельный моментум и откат, time-series моментум, cash-and-carry BTC/ETH, час суток): `./scripts/futures.sh portfolio`. Ни одна не прошла.
- [x] Итерация 7: spot-свечи `./scripts/futures.sh download --spot --set listed --timeframes 1h --timerange 20200301-`, cash-and-carry по набору монет `./scripts/futures.sh portfolio --strategies cash_and_carry_wide cash_and_carry --name iteration7`. Прошла early/development/validation, на holdout −0,67%. Отчёт `docs/futures-iteration-6-7.md`.
- [x] Итерация 8: все USDT-перпетуалы Bybit, включая закрытые (`./scripts/futures.sh history instruments`, `daily`, `pit`, `hourly --shard i/4`), топ-40 по датам. Портфели `portfolio --wide --k 8`, скан `scan --wide --timeframes 1d 4h 1h`. Ничего не прошло.
- [x] Итерация 9: портфель из 12 подтверждённых дневных сигналов. Не прошёл, holdout не тронут. Отчёт `docs/futures-iteration-8-9.md`.
- [x] Итерация 10: уровни объёма и перегретость (`scan --wide --levels`), сделки по подтверждённым сигналам (`trades`), грид-бот (`grid`), плечо. Кандидат `vp_reject_vah` 1h прошёл holdout: +7,1%, Sharpe 0,66. Отчёт `docs/futures-iteration-10.md`.
- [ ] Бумажное наблюдение `vp_reject_vah`: `./scripts/futures.sh paper run` в tmux `paper-vah`, сводка `paper status`. Оценка через 3 месяца или 300 сделок, протокол `docs/paper-vah-protocol.md`.
- [x] Итерация 11: поиск похожих участков (kNN, `analog`), узоры 3 и 24 часа. Ни одна конфигурация не прошла. Отчёт `docs/futures-iteration-11.md`.
- [x] Итерация 12: листинги, отставание от BTC, время суток, каскады, ML, лонги по узору (`families`). Кандидатов нет. Лонги по узору прошли holdout формально, но прибыль из 5 дней. Отчёт `docs/futures-iteration-12.md`.
- [x] Итерация 13: пробои и ложные пробои уровней на 5m и 15m, 210 контрактов с 2024 (`history intraday`, `intraday`). До комиссий около нуля, ни одна из 24 конфигураций не прошла. Отчёт `docs/futures-iteration-13.md`.
- [x] Итерация 14: размер позиции и плечо (`sizing`). Выбор: VAH 5% × 2, squeeze 20% × 2. Плечо ×10 и выше разоряет обе стратегии. Отчёт `docs/futures-iteration-14.md`.
- [x] Итерация 15: пробой, ретест и отскок от уровней с риском 1R (`levels`). Кандидатов нет. На 15m и 1h капитал уходит в ноль, на 4h пробой положительный, но t ниже 2. Отчёт `docs/futures-iteration-15.md`.
- [x] Итерация 16: съём стопа и имбаланс (`imbalance`). На 1h и 4h минус даже с лимитным входом. Связка «имбаланс впереди цены» геометрически пустая, 0 сделок. Отчёт `docs/futures-iteration-16.md`.
- [x] Итерация 17: 10–50 сделок в день, RSI и пробой узкой коробки, 5m–4h, депозит 1 000, плечо ×10 (`pace`). Все 8 конфигураций обнуляют счёт. Отчёт `docs/futures-iteration-17.md`.
- [x] Итерация 18: тейк +1% или +2% при стопе −1%, маржа 1% и 5%, связка RSI и коробки (`tune`). Средняя сделка остаётся отрицательной, на бумагу не поставлено. Отчёт `docs/futures-iteration-18.md`.
- [ ] Бумажные уровни: `paper run --strategy levels` в tmux `paper-levels`. Сводка `paper status --strategy levels`.
- [ ] Архив стакана (`book`, tmux `book-recorder`) копить, пока его хватит на тест стен ликвидности. Исторический стакан Bybit покрывает только ±0,05%.
- [ ] Бумажное наблюдение `squeeze_break_down` 4h: `paper run --strategy squeeze` в tmux `paper-squeeze`. Оценка через 3 месяца или 300 сделок.
- [ ] Модель лимитных входов для кандидата.
- [ ] Порог комиссии для отката на 15m и модель лимитных заявок.
- [ ] Новые данные: стакан, ликвидации.
- [ ] Carry с maker-комиссией и порогом funding выше издержек. Holdout 2026-02-15…2026-11-27 для carry уже потрачен, нужно новое окно.
- [ ] Бумажные портфели. Не начинать, пока кандидат не прошёл holdout.

Не доступны в этой итерации (DATA_UNAVAILABLE): история стакана, история ликвидаций, long/short ratio за весь период.

## Stage 2 и дальше

Не начато, кроме futures research выше. Сюда входят пять отдельных стратегий, режим рынка, риск на сделку, walk-forward, out-of-sample, отчёты, PostgreSQL, FastAPI, Telegram и Grafana.

Параметры stage 1 (ставка 100 USDT, стоп 8%, пороги EMA и ADX) — условия пробы движка. Под доходность они не подбирались.
