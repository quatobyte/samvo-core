# samvo
A modular, scalable multi-agent simulation platform with a parallel computing core for modeling, visualization, and research of complex autonomous systems

Samvo — фреймворк для разработки мультиагентных симуляций. Можно выбрать кинематику 2D/3D или тестовую модель переходов между узлами. Объекты и выборки NumPy работают с одними данными. У каждого участника свой пул `spawn`, превышение бюджета останавливает запуск до публикации результатов шага. Доступны встроенные программы и явно доверенные файлы Python. Недоверенный режим отключён: проверенной песочницы нет. Кадры реплея можно читать без проекта и физического движка. Для возобновления расчёта служат отдельные полные контрольные точки.

## Быстрый старт на Windows

Проверенная среда — CPython 3.13 x64 и PowerShell. Команды запускаются из папки с `pyproject.toml`. Для новой копии репозитория один раз выполни `.\tools\bootstrap.ps1`. Скрипт создаёт локальную `.venv`, устанавливает пакет в редактируемом режиме и запускает проверки.

```powershell
.\.venv\Scripts\Activate.ps1
create scratch/my_project
samvo check scratch/my_project
samvo run scratch/my_project --headless
```

Без активации используй `.\.venv\Scripts\create.exe` и `.\.venv\Scripts\samvo.exe`. В любом новом рабочем каталоге доступна команда `create my_project` при активной среде. Повторный запуск в уже существующий каталог отклоняется. `scratch/` исключён из Git.

За 200 шагов по 5 мс объект со скоростью 1 м/с сместится по X на 1 м с точностью вычислений float64. Вывод — JSON с `steps`, `time_s` и `entities`. Чтобы изменить скорость по расписанию, замени `scratch/my_project/module.py` [примером системы из SDK](docs/SDK.md#системы-и-время--m01) и повтори `samvo run scratch/my_project --headless`. Ожидается смещение на 1,5 м.

Для примера без координат замени `configs/world.yaml` и `module.py` в `scratch/my_project` [примером M02](docs/SDK.md#сущности-и-поля--m02). Повтори `samvo check scratch/my_project` и `samvo run scratch/my_project --headless`. При `seed: 42` в проверенной среде итоговая энергия двух агентов — 69 и 17,875 Дж.

Для [примера M03](docs/SDK.md#модели-мира--m03) используй исходный `configs/world.yaml` шаблона, модуль и настройки `physics` из SDK. После каждого выбора `backend` выполни `samvo check scratch/my_project` и `samvo run scratch/my_project --headless`. Один и тот же модуль даёт X = 2 м с `kinematic` и `node = 2` с `nodes`.

Для [примера M04](docs/SDK.md#снимок-и-команды--m04) оставь исходные YAML шаблона и замени только `module.py`. Выполни `samvo check scratch/my_project` и `samvo run scratch/my_project --headless`. Одна команда задаёт движение на все 200 шагов, итоговое смещение по X — 2 м. Отдельная проверка пакетного контракта: `.\.venv\Scripts\python.exe -m pytest -q tests/test_commands.py tests/test_packets.py`.

Для [примера M05](docs/SDK.md#сенсоры-и-связь--m05) замени `configs/world.yaml` и `module.py` в проекте шаблона. Выполни `samvo check scratch/my_project` и `samvo run scratch/my_project --headless`. После измерения и доставки сообщения вторая точка начинает движение на последнем интервале и достигает X = 2,5 м. Отдельная проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_events.py tests/test_sensors.py tests/test_communication.py tests/test_spatial.py`.

Для [примера M06](docs/SDK.md#программы-и-контроллеры--m06) оставь исходные YAML шаблона и замени `module.py`. Выполни `samvo check scratch/my_project` и `samvo run scratch/my_project --headless`. Итоговые значения счётчиков — 2 и 200. Проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_programs.py tests/test_project.py`.

Для [примера M07](docs/SDK.md#участники-и-бюджеты--m07) добавь `behavior.py` и замени `module.py`. Повтори `samvo check scratch/my_project` и `samvo run scratch/my_project --headless`. При одном и двух воркерах оба счётчика равны 2. Проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_runtime.py tests/test_programs.py tests/test_project.py`.

`samvo check` проверяет пути, параметры связи, YAML выбранного адаптера и совместимость частоты без импорта модуля. Расписание, сенсоры, классы сущностей и значения их полей проверяет `run`. Команда исполняет Python-файл разработчика с правами текущего процесса. Запускай только доверенные проекты.

## Журнал и реплей M08

Для уже созданной `.venv` после обновления установи зависимости: `python -m pip install -c requirements-dev.lock --no-build-isolation -e ".[dev]"` в активированной среде. На исходном шаблоне:

```powershell
samvo run scratch/my_project --headless --log scratch/run.jsonl --log-level INFO
samvo run scratch/my_project --headless --replay scratch/run.svr --frame-hz 10
@'
from pathlib import Path
from samvo.records import Replay
with Replay(Path("scratch/run.svr")) as replay:
    print(replay.frame(100), replay.logs(100))
'@ | python -
```

В кадре 100 точка находится на X ≈ 0,5 м. Флаги записи можно совмещать. Используй новые имена файлов: перезапись запрещена. JSONL — локальный журнал, он может содержать приватный вывод. В реплей попадают только разрешённые записи. [Схема, фильтры и чтение](docs/SDK.md#журнал-и-реплей--m08). Проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_journal.py tests/test_replay.py tests/test_recording.py tests/test_project.py`.

## Сохранение и восстановление M09

На исходном шаблоне, в новом каталоге точек:

```powershell
samvo run scratch/my_project --headless --until 100 --checkpoint scratch/points
samvo run scratch/my_project --headless --restore scratch/points
```

Первая команда сохранит `100.svc` при X ≈ 0,5 м. Вторая продолжит до шага 200 из YAML, X ≈ 1 м. `--until N` задаёт абсолютную границу для обеих команд. Для периодической записи добавь к первой команде `--checkpoint-every 25`. Точки содержат приватную память. Используй только собственные доверенные файлы и неизменённый проект. [Формат, совместимость и ограничения](docs/SDK.md#полные-контрольные-точки--m09). Проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_checkpoint.py tests/test_worker_state.py tests/test_store.py tests/test_project.py`.

## Эксперименты и профиль M10

На исходном шаблоне без воркеров:

```powershell
samvo run scratch/my_project --headless --profile
@'
seeds: [1, 2, 3]
repeats: 2
process_budget: 3
checkpoint_every: 100
'@ | Set-Content -Encoding utf8 scratch/matrix.yaml
samvo experiment scratch/my_project scratch/matrix.yaml --output scratch/series
```

Две сессии одновременно, шесть запусков. Повтори последнюю команду после прерывания: завершённые строки не перезапускаются. В `scratch/series` находятся `manifest.json`, исходные `results.csv` и `results.json`, сводные `aggregates.csv` и `aggregates.json`. Ошибки и тайм-ауты учитываются отдельно от средних. [Пример 2 × 2 × 5, бюджет процессов и единицы измерения](docs/SDK.md#эксперименты-и-профиль--m10). Проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_experiments.py tests/test_profile.py tests/test_results.py`.

## Сцена и отладка M11

В браузере с WebGL 2, из активированной среды. Каждая команда открывает локальный просмотр до Ctrl+C:

```powershell
samvo view scratch/my_project
samvo view scratch/run.svr --assets scratch/my_project
samvo view scratch/my_project --matrix scratch/matrix.yaml --output scratch/view_series
```

Первая команда запускает доверенный модуль на паузе. Выбери UID, нажми «Шаг», включи векторы и следы. Вторая открывает запись M08 с перемоткой, без исполнения проекта. Третья использует матрицу M10: кнопка «Запустить / продолжить» выполняет серию и открывает экспорт CSV/JSON. `--no-browser` только печатает адрес для ручного открытия. [Пример с сенсором, действием, составной моделью и GLB](docs/SDK.md#сцена-и-инструменты--m11). Проверка вехи: `.\.venv\Scripts\python.exe -m pytest -q tests/test_visuals.py tests/test_viewer.py tests/test_project.py`.

## Приёмка из wheel · M12

Из корня репозитория после `bootstrap.ps1` собери пакет в новый временный каталог. Установка в отдельную среду не использует редактируемую копию Samvo. Команды ничего не публикуют.

```powershell
$repo = $PWD.Path
$work = Join-Path $env:TEMP ("Samvo " + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pip wheel . --no-deps --no-build-isolation -w $work
.\.venv\Scripts\python.exe -m venv "$work\env"
Push-Location $work
$wheel = (Get-Item .\samvo-*.whl).FullName
.\env\Scripts\python.exe -m pip install -c "$repo\requirements-dev.lock" $wheel
.\env\Scripts\python.exe -m pip check
.\env\Scripts\python.exe -I -c "import samvo; print(samvo.__file__)"
.\env\Scripts\create.exe my_project
.\env\Scripts\samvo.exe check my_project
.\env\Scripts\samvo.exe run my_project --headless
.\env\Scripts\python.exe -m pip install -c "$repo\requirements-dev.lock" pytest
.\env\Scripts\python.exe -I -m pytest -q "$repo\tests"
Pop-Location
```

Импорт должен вести в `env\Lib\site-packages`. Тесты создают [два разных проекта](docs/SDK.md#два-независимых-проекта--m12) в обоих порядках. Для ручной проверки второго используй тот же `$work` и команды из `env\Scripts`. Повторный `create my_project` должен вернуть код 2 и не перезаписать файлы. [Результаты по решениям 01–35 и ограничения](docs/ROADMAP.md#приёмка-m12).

## Проверка исходников

[AGENTS.md](AGENTS.md) задаёт правила работы, [план](docs/ROADMAP.md) содержит статус вех.

```powershell
.\tools\check.ps1
```

Скрипт проверяет зависимости, Ruff и тесты. На Linux с доступным `/proc` после создания и активации venv — `python -m pip install -e ".[dev]"`, `python -m pip check`, `python -m ruff check .`, `python -m ruff format --check .` и `python -m pytest -q`. Для приёмки wheel на Linux используй новую среду, `env/bin` вместо `env\Scripts` и тот же файл `.whl` вместо `-e .`. Контрольная конфигурация версий для Windows хранится в [requirements-dev.lock](requirements-dev.lock). Полный набор с воркерами и измерением памяти не рассчитан на macOS.

## Карта проекта

- [Итоговая архитектура и диаграммы](docs/ARCHITECTURE.md)
- [35 принятых решений](docs/DECISIONS.md)
- [Цикл исполнения, данные и восстановление](docs/EXECUTION.md)
- [Интерфейс разработчика и форматы](docs/SDK.md)
- [План, зависимости и критерии приёмки](docs/ROADMAP.md)
- [Лицензия MIT](LICENSE)
