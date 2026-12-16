# Проверки и сборка

[Быстрый старт](../../README.md#быстрый-старт) · [Ядро](README.md) · [Запись и эксперименты](RUNS.md) · **Проверки и сборка** · [SDK](../SDK.md)

## Рабочее окружение

В Windows начни с [быстрого старта](../../README.md#быстрый-старт). Для уже созданной `.venv` после обновления зависимостей выполни в активированной среде:

```powershell
python -m pip install -c requirements-dev.lock --no-build-isolation -e ".[dev]"
```

Без активации вызывай `.\.venv\Scripts\create.exe` и `.\.venv\Scripts\samvo.exe` из корня репозитория. С активной средой `create my_project` работает в любом рабочем каталоге. Имя проекта должно быть допустимым идентификатором Python. Если каталог уже есть, `create` вернёт код 2 и оставит файлы на месте.

## Примеры из SDK

Каждую строку начинай с чистого шаблона. Для следующего примера выбери новое имя проекта и подставь его в команды. После правок выполни:

```powershell
samvo check scratch/my_project
samvo run scratch/my_project --headless
```

| Пример | Что изменить в проекте | Ожидаемый результат |
| :--- | :--- | :--- |
| [M01 · Система по расписанию](../SDK.md#системы-и-время--m01) | Замени `module.py`. | За секунду точка пройдёт по X около 1,5 м. |
| [M02 · Агенты без координат](../SDK.md#сущности-и-поля--m02) | Замени `configs/world.yaml` и `module.py`. | При `seed: 42` в проверенной среде у агентов останется 69 и 17,875 Дж. |
| [M03 · Смена модели](../SDK.md#модели-мира--m03) | Оставь исходный `configs/world.yaml`, замени `module.py`, добавь `physics` в манифест и создай `configs/physics.yaml`. Повтори проверку и запуск для каждого `backend` с его настройками. | Один модуль даёт X ≈ 2 м с `kinematic` и `node = 2` с `nodes`. |
| [M04 · Длительная команда](../SDK.md#снимок-и-команды--m04) | Замени `module.py`. | Одна команда задаёт движение на 200 шагов, X ≈ 2 м. |
| [M05 · Сенсор и сообщение](../SDK.md#сенсоры-и-связь--m05) | Замени `configs/world.yaml` и `module.py`. | После измерения и доставки сообщения вторая точка начнёт движение на последнем интервале и достигнет X ≈ 2,5 м. |
| [M06 · Два контроллера](../SDK.md#программы-и-контроллеры--m06) | Замени `module.py`. | Счётчики покажут 2 и 200. |
| [M07 · Пул участника](../SDK.md#участники-и-бюджеты--m07) | Добавь `behavior.py` и замени `module.py`. | При одном и двух воркерах оба счётчика равны 2. |

Для следующих примеров вернись к исходному шаблону: [M08 · Реплей](RUNS.md#как-посмотреть-прошлый-шаг), [M09 · Восстановление](RUNS.md#как-продолжить-расчёт), [M10 · Эксперименты](RUNS.md#серия-экспериментов), [M11 · Сцена](RUNS.md#сцена-в-браузере).

## Проверка исходников

Запусти из корня репозитория в PowerShell:

```powershell
.\tools\check.ps1
```

Скрипт проверяет зависимости, запускает Ruff и тесты. Контрольные версии для Windows перечислены в [requirements-dev.lock](../../requirements-dev.lock).

<details>
<summary>Команды для проверки отдельных вех</summary>

```powershell
# M04: команды и пакеты
.\.venv\Scripts\python.exe -m pytest -q tests/test_commands.py tests/test_packets.py

# M05: события, сенсоры и связь
.\.venv\Scripts\python.exe -m pytest -q tests/test_events.py tests/test_sensors.py tests/test_communication.py tests/test_spatial.py

# M06: программы и контроллеры
.\.venv\Scripts\python.exe -m pytest -q tests/test_programs.py tests/test_project.py

# M07: участники и бюджеты
.\.venv\Scripts\python.exe -m pytest -q tests/test_runtime.py tests/test_programs.py tests/test_project.py

# M08: журнал и реплей
.\.venv\Scripts\python.exe -m pytest -q tests/test_journal.py tests/test_replay.py tests/test_recording.py tests/test_project.py

# M09: контрольные точки
.\.venv\Scripts\python.exe -m pytest -q tests/test_checkpoint.py tests/test_worker_state.py tests/test_store.py tests/test_project.py

# M10: эксперименты и профиль
.\.venv\Scripts\python.exe -m pytest -q tests/test_experiments.py tests/test_profile.py tests/test_results.py

# M11: сцена и отладка
.\.venv\Scripts\python.exe -m pytest -q tests/test_visuals.py tests/test_viewer.py tests/test_project.py
```

</details>

На Linux с доступным `/proc` создай и активируй виртуальную среду, затем выполни:

```bash
python -m pip install -e ".[dev]"
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

Воркеры требуют CPython на Windows или Linux с доступным `/proc`. Для измерения пика памяти нужен Windows API или Linux с доступным `/proc` даже без воркеров. Полный набор проверок не рассчитан на macOS.

## Установка из wheel

Для приёмки M12 собери пакет из корня репозитория после `bootstrap.ps1`. Команды создадут отдельную среду во временном каталоге и установят собранный пакет без ссылки на рабочую копию. Публикации нет.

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

Путь импорта должен вести в `env\Lib\site-packages`. Тесты создают [два независимых проекта](../SDK.md#два-независимых-проекта--m12) в обоих порядках. Для ручной проверки второго вернись в `$work` и используй команды из `env\Scripts`. На Linux установи тот же `.whl` в новую среду вместо `-e .` и вызывай команды из `env/bin`.

[Результаты приёмки по решениям 01–35](../ROADMAP.md#приёмка-m12) · [Ограничения](../ROADMAP.md#ограничения-m12)

## Публикация в GitHub Wiki

Редактируй страницы в `docs/wiki/`. После изменений в `main` [Sync Wiki](../../.github/workflows/wiki.yml) обновит вкладку **Wiki**. Для публикации нужен встроенный `GITHUB_TOKEN` с правом `contents: write`. Личный токен не нужен.

Перед первым запуском открой **Settings → General → Features**, включи **Wikis** и сохрани первую страницу `Home` во вкладке **Wiki**. Её содержимое заменит `docs/wiki/README.md`. Если изменения уже попали в `main`, выбери **Actions → Sync Wiki → Run workflow** и ветку `main`.

Для новой страницы добавь файл `.md` прямо в `docs/wiki/`. Начни его с заголовка `# Название`: он появится в боковом меню. Ссылки на другие страницы пиши как в репозитории, например `RUNS.md#серия-экспериментов`. При публикации [скрипт](../../tools/sync_wiki.py) заменит их адресами Wiki, а ссылки на SDK и код направит в `main`.

Правки опубликованных страниц и меню через сайт затрутся при следующей синхронизации. Если удалить исходник, скрипт уберёт из Wiki только страницу со своей служебной меткой.
