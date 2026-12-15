# samvo
A modular, scalable multi-agent simulation platform with a parallel computing core for modeling, visualization, and research of complex autonomous systems

Samvo — фреймворк для разработки мультиагентных симуляций. Можно выбрать кинематику 2D/3D или тестовую модель переходов между узлами. Объекты и выборки NumPy работают с одними данными. **В M07** каждому участнику выделяется отдельный пул `spawn`. Контроллеры закреплены за процессами, превышение бюджета останавливает запуск до публикации результатов шага. Доступны встроенные программы и явно доверенные файлы Python. Недоверенный режим отключён: проверенной песочницы нет. Графика и сохранение мира пока не реализованы.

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

## Работа с Codex

Открой в Codex папку с этим README. [AGENTS.md](AGENTS.md) задаёт правила, [план разработки](docs/ROADMAP.md) указывает текущую задачу. Первая команда для продолжения работы

> Выполни только M08 по prompts/M08.md. Сверь изменения с docs/DECISIONS.md, прогони проверки и обнови статус в docs/ROADMAP.md. Без коммита и push.

```powershell
.\tools\check.ps1
```

Скрипт проверяет зависимости, Ruff и тесты. Альтернатива на Linux или macOS после создания и активации venv — `python -m pip install -e ".[dev]"`, `python -m ruff check .`, `python -m ruff format --check .` и `python -m pytest -q`. Контрольная конфигурация версий для Windows хранится в [requirements-dev.lock](requirements-dev.lock).

## Карта проекта

- [Итоговая архитектура и диаграммы](docs/ARCHITECTURE.md)
- [35 принятых решений](docs/DECISIONS.md)
- [Цикл исполнения, данные и восстановление](docs/EXECUTION.md)
- [Интерфейс разработчика и форматы](docs/SDK.md)
- [План, зависимости и критерии приёмки](docs/ROADMAP.md)
- [Лицензия MIT](LICENSE)
