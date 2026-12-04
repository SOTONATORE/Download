#!/usr/bin/env python3
"""
search.py

Недостающее звено между generate_queries.py и download.py: читает requests.json
(сгенерированный generate_queries.py) и для каждого сегмента подбирает
подходящее стоковое/архивное фото или видео на pexels/pixabay/wikimedia/nasa/loc,
используя лицензионный фильтр, текстовый фильтр по сущностям и CLIP-ранжирование
по схожести превью с текстом запроса.

На выходе:
    links.txt        - строки "номер: URL" в формате, который уже понимает
                        download.py (передаётся туда как переменная окружения
                        INPUT_LINKS)
    backup_links.txt - тот же формат "номер: URL", но резервная ссылка на ДРУГОЙ
                        файл для того же сегмента (передаётся в download.py как
                        INPUT_BACKUP_LINKS) - используется, если скачивание
                        primary-ссылки не удалось из-за транзиентного сбоя
                        соединения. Покрывает не все номера из links.txt - для
                        части сегментов backup просто не находится, это
                        нормальный случай (см. try_claim_backup)
    missing.txt      - номера сегментов, для которых ничего подходящего не нашлось
    min_durations.json - {"номер": секунды} ТОЛЬКО для видео-сегментов (type=video, не skip),
                        у которых есть строка в итоговом links.txt (ненайденные в файл не
                        попадают; тип - итоговый, после переключения);
                        лежит в том же каталоге, что и links.txt; значение = min_duration из
                        requests.json без изменений (читает download.py)

Использование:
    python search.py --input requests.json --links-output links.txt \
        --backup-links-output backup_links.txt --missing-output missing.txt

Переменные окружения:
    PEXELS_API_KEY, PIXABAY_API_KEY   - обязательны (в т.ч. для broad-варианта каскада)
    SEARCH_SEM_PEXELS / _PIXABAY / _WIKIMEDIA / _NASA / _LOC
        - per-site семафоры одновременных запросов (умолч. 5/5/10/10/10)
    SEARCH_LOC_MIN_INTERVAL_SECONDS
        - глобальный (на весь запуск, не per-задача) минимальный интервал между
          ПОСЛЕДОВАТЕЛЬНЫМИ запросами к LOC, вне зависимости от того, сколько
          сегментов обрабатывается параллельно. Это отдельный механизм от
          SEARCH_SEM_LOC: семафор ограничивает только конкурентность (сколько
          запросов летит ОДНОВРЕМЕННО), а не частоту (сколько запросов в секунду
          в принципе уходит) - при высокой глобальной параллельности сегментов
          семафор сам по себе не мешает 10 запросам уйти почти синхронно, а затем
          ещё 10 через долю секунды, и LOC отвечает 429 почти на всё подряд.
          Официальный лимит LOC (https://www.loc.gov/apis/json-and-yaml/working-within-limits/)
          - 20 запросов/мин у JSON/YAML API, при превышении - блокировка IP на 1 ЧАС
          (не на минуту!). Умолч. 3.2 сек (~18.75 запросов/мин, ~6% запас от потолка -
          пересчитано по итогам реального прогона на 126 сегментах, где именно этот
          интервал оказался доминирующим узким местом всего скрипта: 104 из 126
          сегментов трогали LOC, а при старом значении 5.0с/~12 запросов/мин, ~40%
          запас, это одно давало ~520с из ~620с общего времени прогона). 3.2с - намеренно
          НЕ математически ровно 5% запаса (=3.158с), а округлено В БОЛЬШУЮ сторону
          (~6.25% запаса) - чтобы дрожание таймингов asyncio/event loop не утащило
          фактическую частоту выше 19 запросов/мин и не спровоцировало тот самый часовой
          бан, который вся эта конструкция должна предотвращать. Если 429 всё равно
          появляются - увеличивайте (сначала обратно к 5с, если совсем плохо - выше).
    SEARCH_LOC_PREVIEW_MIN_INTERVAL_SECONDS
        - лимитер для скачивания превью LOC (tile.loc.gov, лимит 150/мин). Умолч. 0.45с.
    SEARCH_WIKIMEDIA_PREVIEW_MIN_INTERVAL_SECONDS
        - глобальный лимитер между последовательными запросами превью Wikimedia Commons
          (upload.wikimedia.org) для защиты от 429 при высокой конкурентности (умолч. 0.35с).
    SEARCH_WIKIMEDIA_PREVIEW_CONCURRENCY
        - семафор одновременных загрузок превью Wikimedia Commons (умолч. 3).
    SEARCH_LOC_TIMEOUT_SECONDS
        - таймаут поискового запроса к LOC (умолч. 30с; увеличено с 15с, чтобы устранить
          постоянные таймауты на 1-й попытке из-за медленного холодного поиска LOC).
    SEARCH_GLOBAL_CONCURRENCY  - сколько сегментов обрабатывать параллельно (умолч. 40)
    SEARCH_CLIP_CONCURRENCY   - сколько CLIP-инференсов одновременно (умолч. 2, CPU-bound)
    SEARCH_CANDIDATES_PER_SITE - сколько топ-кандидатов с сайта пускать под CLIP (умолч. 5)
    SEARCH_CLIP_MODEL / SEARCH_CLIP_PRETRAINED - модель open_clip (умолч. ViT-B-32-quickgelu / openai)
    SEARCH_SIM_MIN_THRESHOLD   - нижняя страховка: кандидат с own_sim ниже не принимается
        ни по какому критерию (умолч. 0.21 - см. "Шестое уточнение" в докстринге ниже)
    SEARCH_SIM_ACCEPT_THRESHOLD - абсолютный критерий принятия (умолч. 0.30 - см. там же)
    SEARCH_REL_TOP_N (умолч. 10 - потолок), SEARCH_REL_MARGIN (0.03), SEARCH_FLAT_SPREAD (0.03)
        - относительная оценка, см. раздел "Относительная оценка CLIP" ниже
    MEDIA_MODE - 1 (смешанный, по умолч. при пустом/отсутствующем), 2 (только видео), 3 (только
        фото). Иное значение - остановка с сообщением. В режиме 2 не опрашиваются сайты, не
        отдающие видео из белого списка (сейчас wikimedia), каждый пропуск пишется в лог.
        Тип сегмента всё равно берётся из requests.json (seg.type).
        Только в режиме 1: если по типу из requests.json нет кандидата, принятого по abs/rank,
        каскад повторяется с ДРУГИМ типом (image <-> video) по тем же запросам; best-effort - только
        если не принят никто ни по одному из типов (см. process_segment_inner). Итоговый тип
        сегмента попадает в min_durations.json. В режимах 2 и 3 переключения нет.
    SEARCH_PIXABAY_STRICT_TYPES - типы контента в запросах к Pixabay (умолч. 1): для видео
        добавляется video_type=film, для фото image_type=photo (отсекает анимацию, 3D-рендеры,
        иллюстрации). 0/false/no/off - параметры не добавляются (прежнее поведение). Читается один раз.
    SEARCH_DIRECT_LINKS - 1 (умолч., также при пустом/отсутствующем): для Pexels/Pixabay в links.txt и
        backup_links.txt пишется ПРЯМАЯ ссылка на файл из ответа поиска (download.py качает её без
        запроса к API); 0 - всегда page_url, как раньше. Другое значение - остановка с ошибкой.
        Прямая ссылка используется, только если расширение её пути (jpg/jpeg/png для фото,
        mp4/mov/avi для видео - по media_formats) соответствует типу и хост входит в CDN-хосты,
        которые download.py считает прямыми; иначе пишется page_url (откаты считаются в сводке).

Возвращаемые коды:
    0 - links.txt и missing.txt успешно записаны (даже если часть/все сегменты в missing)
    1 - структурная ошибка (невалидный API-ключ, битый requests.json и т.п.)

Зависимости:
    pip install aiohttp pillow open_clip_torch
    (torch лучше ставить отдельно, CPU-only wheel, см. комментарий в конце файла)

ВАЖНОЕ ДОПУЩЕНИЕ по интерпретации п.6-7 исходного ТЗ (спецификация была неоднозначна
в этом месте): "лучший кандидат сайта >= порога accept" останавливает перебор сайтов, но
выбор и дедуп-бронирование всегда идёт по НАКОПЛЕННОМУ пулу кандидатов (>= порога min) со
всех уже пройденных сайтов, отсортированному по убыванию similarity - а не только по
кандидатам текущего (последнего) сайта. Это единственное прочтение, совместимое одновременно
с "не пробовать остальные сайты" (п.6) и "среди кандидатов ПО ВСЕМ ПЕРЕБРАННЫМ САЙТАМ" (п.7).
Если имелось в виду не так - легко поменять в try_claim_pool/process_segment.

Второе допущение: правило "нет превью для CLIP -> дисквалифицировать именно этого
кандидата, не весь сайт" (изначально уточнено для видео на Wikimedia) применено ко ВСЕМ
сайтам единообразно в fetch_preview_bytes/score_candidates - это строго безопаснее и
не создаёт особых случаев.

Третье допущение (rate-limiting LOC): семафор SEARCH_SEM_LOC и rate-limiter
SEARCH_LOC_MIN_INTERVAL_SECONDS решают РАЗНЫЕ задачи и работают одновременно -
семафор по-прежнему ограничивает, сколько запросов к LOC могут физически висеть
в полёте одновременно, а rate-limiter поверх этого гарантирует минимальный зазор
по времени между началом двух последовательных запросов (глобально по всему
запуску, а не per-сегмент/per-задача).

Четвёртое (важное) уточнение по LOC, добавленное после реального прогона: по
официальной документации LOC (working-within-limits) превышение лимита JSON/YAML
API (20 запросов/мин) приводит к блокировке IP на ЦЕЛЫЙ ЧАС, а не к обычному
кратковременному 429. Это значит, что как только LOC один раз ответил 429,
дальнейшие ретраи с exponential backoff (секунды-десятки секунд) внутри ТЕКУЩЕГО
запуска бессмысленны - блокировка всё равно не снимется за время работы CI-джобы.
Поэтому search_loc теперь вызывает http_get_json с treat_429_as_exhaustion=True
(как pexels/pixabay) - первый же 429 сразу помечает "loc" исчерпанным на весь
остаток запуска, вместо повторных попыток достучаться до сайта, который уже точно
не ответит. Сегменты, где loc стоит не последним в sites, просто продолжают перебор
остальных сайтов - это поведение уже было и не менялось.

Также LOC может отдать вместо JSON html-страницу с CAPTCHA при перегрузке на своей
стороне (см. ту же страницу документации: "users may encounter ... HTML pages with
CAPTCHAs even when operating below the rates listed above") - это ловится отдельно
как aiohttp.ContentTypeError при попытке resp.json() и обрабатывается так же, как
429 (тот же treat_429_as_exhaustion), т.к. по сути это тот же сигнал "нас блокируют".

Пятое (критичное) уточнение - баг конфигурации CLIP, найденный после прогона с
0 найденных из 126 сегментов СРАЗУ ПО ВСЕМ сайтам (не только loc): модель бралась
как SEARCH_CLIP_MODEL=ViT-B-32 (без суффикса) с pretrained=openai. Это известный
баг open_clip (https://github.com/mlfoundations/open_clip/issues/771): чекпоинт
"openai" для B/32 обучен с QuickGELU-активацией, но конфиг архитектуры "ViT-B-32"
(без суффикса) по умолчанию использует обычный GELU - в логах это видно как warning
"QuickGELU mismatch between final model config (quick_gelu=False) and pretrained tag
'openai' (quick_gelu=True)". Из-за этого модель технически загружается и работает
без ошибок, но выдаёт бессмысленные эмбеддинги - и КАЖДЫЙ кандидат на КАЖДОМ сайте
получает around-случайный/заниженный similarity, падающий ниже порога. Это системная
причина сразу для всех сайтов одновременно, не связанная с лицензиями, запросами или
сущностями. Исправлено: дефолт SEARCH_CLIP_MODEL сменён на ViT-B-32-quickgelu (тот же
pretrained=openai, но с правильной активацией).

Шестое уточнение (по итогам прогона на 126 сегментах после фикса QuickGELU) - пороги
similarity были подобраны "на глаз" и оказались нереалистично высокими для СЫРОГО (без
температурного скейлинга/софтмакса) косинусного сходства CLIP: у настоящих релевантных
пар текст-картинка raw cosine similarity типично лежит в диапазоне ~0.2-0.35, а не
0.5-0.85, как было выставлено изначально. Сводка по прогону это подтвердила напрямую:
pexels/loc присылали в CLIP сотни нормальных кандидатов с avg similarity 0.20-0.28 и
best 0.33-0.36 - это здоровые значения для настоящих совпадений, просто ниже прежнего
порога отсечения 0.5, из-за чего пул почти всегда оказывался пуст. Пороги пересчитаны
под этот диапазон (SIM_MIN_THRESHOLD 0.5->0.21, SIM_ACCEPT_THRESHOLD 0.85->0.30) и
вынесены в переменные окружения SEARCH_SIM_MIN_THRESHOLD / SEARCH_SIM_ACCEPT_THRESHOLD,
чтобы их можно было донастроить по факту (например по перцентилю на своей выборке
сегментов), не трогая код.

Седьмое уточнение - у pixabay и wikimedia в тестовом прогоне 100% превью не скачивались
(fetch_preview_bytes возвращал None для всех кандидатов, 0 ушло в CLIP), при этом сам
поиск (raw/license/keyword) отрабатывал нормально. Причина - типичная защита CDN от
хотлинкинга: запрос к самому медиафайлу без Referer (иногда и Origin), указывающего на
страницу-источник, отклоняется (403/406 и т.п.), даже если User-Agent в порядке (User-
Agent уже был поправлен раньше для API-запросов к Wikimedia, но не для скачивания самих
превью-картинок). Исправлено: fetch_preview_bytes теперь подставляет Referer (и Origin,
выведенный из него) по каждому сайту - для wikimedia используется page_url конкретного
кандидата (страница файла), если он есть, иначе общий https://commons.wikimedia.org/;
для остальных сайтов - их основной домен. Также при неуспехе (status != 200 или сетевая
ошибка) теперь логируется DEBUG-строка с сайтом, id кандидата, HTTP-статусом и превью
тела ответа - раньше fetch_preview_bytes молча возвращал None без единой детали, что и
не давало отличить блокировку по Referer от любой другой причины.

Восьмое уточнение - text_matches_keywords делал точное вхождение подстроки, из-за чего
разные способы транслитерации одного и того же имени (например "Abdulmecid" в
entity_keywords против "Abdülmecid" в тексте кандидата, или "Abdul Mejid" против
"Abdulmecid") не совпадали, хотя семантически это один и тот же человек. Не подключая
внешних fuzzy-библиотек, добавлены два дешёвых слоя поверх прежней точной проверки:
(1) нормализация через unicodedata (NFKD + снятие комбинирующих диакритических знаков),
которая сама по себе схлопывает "Abdülmecid" -> "abdulmecid"; (2) до-проверка на уровне
отдельных слов текста через стандартный difflib.SequenceMatcher (стандартная библиотека,
без новых зависимостей) с порогом схожести - ловит близкие, но не идентичные варианты
написания вроде "Mejid"/"Mecid". Это осознанно не полноценный fuzzy-matching (без
rapidfuzz и т.п.) - как и просили, достаточно "чего-то попроще" поверх точного совпадения.

Девятое уточнение - баг в самой реализации восьмого пункта, найденный по логу реального
прогона: entity_keywords вида "Abdulmecid II" / "Абдул-Меджид II" (многословные, с
римской цифрой и/или дефисом) НИ РАЗУ не проходили фильтр, хотя у LOC на них находилось
всего 1-2 сырых кандидата - т.е. почти наверняка релевантных, отсеянных ошибочно. Причина:
_fuzzy_word_match сравнивал ключевую фразу ЦЕЛИКОМ (например "abdulmecid ii" или
"абдул-меджид ii" одной строкой) с ОТДЕЛЬНЫМИ словами текста кандидата - при такой разнице
в длине difflib.SequenceMatcher.ratio() почти всегда оказывается ниже порога, даже если
имя в тексте присутствует дословно. Дефис в "Абдул-Меджид" дополнительно ломал даже точное
вхождение подстроки (текст мог использовать пробел вместо дефиса или наоборот). Исправлено:
text_matches_keywords теперь токенизирует ключевую фразу ТЕМ ЖЕ способом (_WORD_RE), что и
текст кандидата, и требует, чтобы КАЖДОЕ значимое слово фразы (длиннее _MIN_FUZZY_WORD_LEN)
нашлось в тексте кандидата точно или fuzzy-приближённо - короткие токены (римские цифры,
инициалы) в этой пословной проверке пропускаются и не блокируют совпадение по остальным
словам той же фразы, а не отбрасывают всю фразу целиком, как раньше.

Десятое уточнение - найдено по DEBUG-логу реального прогона (round 4): у ПРЯМОГО pixabay
(media_type="video") preview_url оказывался None у 100% кандидатов (105/105 во всех 21
сегменте, где pixabay был первичным сайтом), при этом pixabay_broad (тогда ещё pixabay_fallback) работал почти
нормально (missing только 15/235). Причина - устаревшее допущение о структуре ответа
Pixabay Video API: код брал hit.get("picture_id") и строил превью через vimeocdn
(https://i.vimeocdn.com/video/{picture_id}_200x150.jpg), но проверка по актуальной
официальной документации (https://pixabay.com/api/docs/) показала, что в СЕГОДНЯШНЕМ
ответе /api/videos/ поля "picture_id" на верхнем уровне хита нет вообще - вместо этого
у каждого видео есть "videos": {large/medium/small/tiny}, и превью-картинка лежит в
videos.<size>.thumbnail. (Кандидаты, на которых это всплыло, по текстам тегов - явно
видео, не фото: "time lapse", "aerial, drone, cinematic", "live wallpaper" и т.п. - это
подтверждает, что 105/105 отказов пришлись именно на видео-ветку, а не на фото.) У фото
(previewURL/webformatURL) структура ответа не менялась и совпадает с текущими доками -
там всё было верно уже раньше. Исправлено: для video берём первый доступный thumbnail
из videos.tiny -> small -> medium -> large (tiny предпочтителен - меньше трафика для
CLIP, где точность превью не критична, важна только similarity с текстом).

Одиннадцатое уточнение (Этап 1 стабилизации):
1. CDN превью Wikimedia Commons (upload.wikimedia.org) банил скрипт по 429 из-за
   одновременных запросов от 40 параллельных сегментов (в логе было 43 отсеянных кандидата).
   Добавлены WIKIMEDIA_PREVIEW_MIN_INTERVAL_SECONDS (0.35с) и WIKIMEDIA_PREVIEW_CONCURRENCY (3),
   а в fetch_preview_bytes добавлена честная обработка 429 с учетом заголовка Retry-After
   и паузой перед попыткой 2 вместо прежнего мгновенного return None.
2. Защита от связки "primary LOC + backup LOC": если primary взят с LOC, try_claim_backup
   больше НЕ берет дубликат с LOC (возвращает None). В find_backup для LOC primary принудительно
   подключаются pexels и pixabay, что позволяет найти независимый кросс-сайтовый backup по
   каскаду запросов (broad идёт на pexels/pixabay) и спасает файл при часовом бане LOC на этапе download.py.
3. Фильтрация URL в search_loc: исключены страницы виртуальных выставок (/exhibits/), блогов
   и порталов, которые возвращают HTML при запросе ?fo=json (баг сегмента 6). Принимаются только
   оцифрованные каталожные объекты (/item/ и /resource/).
4. Обогащение текста LOC: поле subject/subjects включено в text кандидата, что спасает до 44%
   кандидатов от ложного отсева фильтром сущностей (Анкара, Мехмед VI, Сан-Ремо и др.).
5. Поиск Wikimedia Commons дополнен filetype:bitmap для картинок, исключая 500+ сканов PDF/DjVu.
6. Таймаут поиска LOC увеличен до 30 секунд (SEARCH_LOC_TIMEOUT_SECONDS=30) для устранения
   постоянных таймаутов на первой попытке холодного поиска.

Относительная оценка CLIP:
 - Перед поиском scene всех сегментов кодируются ОДИН раз (батчи по 64) в матрицу нормализованных
   векторов. Превью кандидата кодируется один раз (кэш по (site, kind, cand_id), только вектор ~2 КБ);
   сходство со всеми scene - одно матричное умножение. Текст запроса в CLIP больше не кодируется.
 - Принят, если own_sim >= SIM_MIN_THRESHOLD (0.21) И (а) его сегмент в топ-N сходств среди всех
   сегментов, или (б) own_sim >= SIM_ACCEPT_THRESHOLD (0.30). N без явного SEARCH_REL_TOP_N =
   max(3, min(10, ceil(5% сегментов))); явное значение берётся как есть.
 - "Чужой": другая scene выше собственной больше чем на SEARCH_REL_MARGIN (0.03) - не принимается
   по рангу (а); абсолютный критерий (б) остаётся в силе.
 - Однотемные ролики: если разброс сходств кандидата по scene меньше SEARCH_FLAT_SPREAD (0.03),
   ранг неинформативен - решает только (б) и нижняя страховка.
 - Порядок best-effort: сначала кандидаты не "чужие" (по убыванию own_sim), потом "чужие".
 - Для калибровки смотрите строки "Сегмент N: выбран site/id [вариант] own_sim rank причина" и
   итоги "Итог выбора primary/backup" (по рангу / абс. порогу / best-effort по причинам, min/median/max
   own_sim). Пороги 0.21 / 0.30 / margin 0.03 заданы по оценке и подбираются по этому итогу.
 - Режим "лучший из найденного": если по всему каскаду никто не принят, берётся лучший по own_sim
   (ключ статистики best-eff); так же и для backup. Ручной проверки нет.

Каскад запросов (requests.json: query_narrow / query_medium / query_broad):
 - Порядок вариантов: первый сайт сегмента архивный (wikimedia/loc/nasa) -> narrow, medium,
   broad; первый сайт сток (pexels/pixabay) -> medium, narrow, broad. Каскад ленивый:
   следующий вариант запускается, только если предыдущий не дал принятого и
   заклеймленного кандидата (build_cascade - чистая функция, run_variant - оценка варианта).
 - Сайты: при архивном первом сайте narrow/medium идут ТОЛЬКО на архивные сайты из seg.sites
   (имена собственные не уходят на Pexels, лимит 200/час не тратится); при стоковом первом
   сайте - на все сайты из seg.sites; broad всегда только на pixabay и pexels.
 - Pixabay в любом списке сайтов стоит ПЕРЕД Pexels (лимит Pixabay щедрее); дублей нет.
 - Фильтр сущностей (entity_filter_applies): только narrow/medium и только архивные сайты;
   для broad и стоковых сайтов никогда. Исключение skip_keyword_filter (pexels+video) сохранено.
 - Дедупликация: вариант пропускается, если запрос пуст/None или совпадает (без регистра, с
   схлопнутыми пробелами) с уже включённым вариантом на пересекающихся сайтах.
 - Ключи статистики: narrow/medium - имя сайта, broad - "<сайт>_broad", backup - "<сайт>_backup".
 - Backup использует тот же каскад; сайты варианта пересекаются с допустимыми для backup.
 - Проверка без сети: python search.py --selftest

Слабое/сильное принятие, вариант name, потолки кандидатов, блок-лист Wikimedia:
 - Сильное принятие (is_strong): причина "abs" либо (ранг <= 2 и own_sim >= STRONG_OWN_SIM,
   env SEARCH_STRONG_OWN_SIM, умолч. 0.24). Если принятые есть, но все слабые, каскад идёт дальше;
   после последнего варианта клеймится лучший по own_sim из всех слабых (в логе "принят, слабый").
   Ранний выход по сайтам внутри варианта - только при сильном принятом.
 - Вариант "name" (только для is_entity и архивного первого сайта): после medium, перед broad;
   запрос - первый латинский элемент entity_keywords; сайты и фильтр сущностей как у medium;
   ключ статистики - имя сайта; дедупликация прежняя. Имена вариантов: narrow, medium, name, broad.
 - Потолки кандидатов под CLIP: SEARCH_CANDIDATES_STOCK (15; pexels, pixabay) и
   SEARCH_CANDIDATES_ARCHIVE (8; wikimedia, loc, nasa). Явно заданный SEARCH_CANDIDATES_PER_SITE
   перекрывает оба для всех сайтов (candidates_cap).
 - Блок-лист Wikimedia (WIKIMEDIA_BLOCKLIST_WORDS; env SEARCH_WIKIMEDIA_BLOCKLIST - слова через
   запятую, пустая строка отключает): кандидат отсеивается до CLIP, если в его тексте есть слово
   блок-листа, которого нет в scene (wikimedia_blocked); счётчик - blocked_total в сводке по воронке.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import functools
import io
import json
import logging
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import unicodedata
from collections import Counter, deque
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, Awaitable, Callable, Collection, Mapping, Optional, Sequence
from urllib.parse import urlparse

from media_formats import (
    VIDEO_EXTENSIONS,
    FormatRejectStats,
    ext_from_name,
    is_allowed_ext,
)

try:
    import aiohttp
except ImportError:
    print("Не найден aiohttp. Установите: pip install aiohttp", file=sys.stderr)
    sys.exit(1)

try:
    import torch
    import open_clip
    from PIL import Image
except ImportError:
    print(
        "Не найдены torch/open_clip/pillow. Установите (CPU-only torch, чтобы не тянуть "
        "CUDA-сборку в CI):\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
        "  pip install open_clip_torch pillow\n",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Константы и настройки из окружения
# ---------------------------------------------------------------------------

DEFAULT_SEARCH_INPUT = "requests.json"
# SRT с начальными временами сегментов (final.srt - тот же файл, что нумерует requests.json).
DEFAULT_SRT_PATH = "final.srt"
DEFAULT_LINKS_OUTPUT = "links.txt"
DEFAULT_MISSING_OUTPUT = "missing.txt"
DEFAULT_BACKUP_LINKS_OUTPUT = "backup_links.txt"
DEFAULT_BACKUP_MISSING_OUTPUT = "backup_missing.txt"
BACKUP_EXTRA_SITES = [
    x.strip().lower()
    for x in os.environ.get("SEARCH_BACKUP_EXTRA_SITES", "").split(",")
    if x.strip()
]

MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 4
MAX_BACKOFF_SECONDS = 60

# См. "Шестое уточнение" в докстринге модуля: raw CLIP cosine similarity для реально
# релевантных пар текст-картинка типично лежит в диапазоне ~0.2-0.35, а не 0.5-0.85 -
# пороги пересчитаны под это и вынесены в окружение, чтобы их можно было донастроить
# без правки кода (например по перцентилю на собственной выборке сегментов).
SIM_ACCEPT_THRESHOLD = float(os.environ.get("SEARCH_SIM_ACCEPT_THRESHOLD", 0.30))
SIM_MIN_THRESHOLD = float(os.environ.get("SEARCH_SIM_MIN_THRESHOLD", 0.21))

# Относительная оценка (см. раздел "Относительная оценка CLIP" в докстринге модуля).
_REL_TOP_N_ENV = os.environ.get("SEARCH_REL_TOP_N")
REL_TOP_N_EXPLICIT = bool(_REL_TOP_N_ENV)
REL_TOP_N = int(_REL_TOP_N_ENV) if _REL_TOP_N_ENV else 10  # без явной установки - потолок
REL_TOP_N_FRACTION = 0.05
REL_MARGIN = float(os.environ.get("SEARCH_REL_MARGIN", 0.03))
FLAT_SPREAD = float(os.environ.get("SEARCH_FLAT_SPREAD", 0.03))
SCENE_ENCODE_BATCH = 64

# Потолки кандидатов под CLIP: сток дешёвый (превью без лимитеров), архивы дороги (лимитеры превью).
# SEARCH_CANDIDATES_PER_SITE, если задан явно, перекрывает оба потолка для всех сайтов.
_CAND_PER_SITE_ENV = os.environ.get("SEARCH_CANDIDATES_PER_SITE")
CANDIDATES_OVERRIDE: Optional[int] = int(_CAND_PER_SITE_ENV) if _CAND_PER_SITE_ENV else None
CANDIDATES_STOCK = int(os.environ.get("SEARCH_CANDIDATES_STOCK", 15))
CANDIDATES_ARCHIVE = int(os.environ.get("SEARCH_CANDIDATES_ARCHIVE", 8))

# "Сильное" принятие: см. is_strong.
STRONG_OWN_SIM = float(os.environ.get("SEARCH_STRONG_OWN_SIM", 0.24))

# Блок-лист типов контента Wikimedia (марки, карты, сканы...). Пустая строка в env - отключить.
_DEFAULT_WM_BLOCKLIST = (
    "stamp", "stamps", "coin", "coins", "banknote", "banknotes", "map", "maps", "poster",
    "logo", "flag", "flags", "coat of arms", "diagram", "newspaper", "book cover",
    "title page", "page",
    "calendar", "document", "chart", "infographic", "emblem", "id card", "passport",
)
# Общий список "мусорных типов кадра": для этих слов исключение "слово есть в scene" в
# wikimedia_blocked НЕ действует (блокируются всегда, если слово есть в блок-листе).
# Множественное число учитывается формами w / w+s / w без s. SEARCH_WIKIMEDIA_STRICT_BLOCK=0 -
# вернуть прежнее поведение (исключение по сцене для всех слов).
WIKIMEDIA_STRICT_BLOCK_WORDS: tuple = (
    "map", "calendar", "document", "chart", "diagram", "infographic", "flag", "emblem",
    "coat of arms", "newspaper", "ID card", "passport",
)
WIKIMEDIA_STRICT_BLOCK: bool = (
    os.environ.get("SEARCH_WIKIMEDIA_STRICT_BLOCK", "1").strip().lower() not in ("0", "false", "no", "off")
)

# Pixabay: ограничение типа контента (видео -> video_type=film, фото -> image_type=photo).
# SEARCH_PIXABAY_STRICT_TYPES=0 - параметры не добавляются (прежнее поведение).
PIXABAY_STRICT_TYPES: bool = (
    os.environ.get("SEARCH_PIXABAY_STRICT_TYPES", "1").strip().lower() not in ("0", "false", "no", "off")
)

# Режим источников (SEARCH_SOURCES_MODE): 1 = микс (по умолчанию), 2 = только архивные,
# 3 = только стоки. Любое другое значение игнорируется (WARNING в amain) и берётся микс.
# Числа 1/2/3 нигде в коде не используются напрямую - только эти константы.
# (Не путать с MEDIA_MODE: тот независим и нумеруется иначе.)
SOURCES_MIX = 1
SOURCES_ARCHIVE = 2
SOURCES_STOCK = 3
SOURCES_MODE_DEFAULT = SOURCES_MIX
SOURCES_MODE_NAMES = {
    SOURCES_MIX: "микс, без ограничений",
    SOURCES_ARCHIVE: "только архивные: wikimedia/loc/nasa, broad не выполняется",
    SOURCES_STOCK: "только стоки: pexels/pixabay",
}
_SOURCES_MODE_RAW = os.environ.get("SEARCH_SOURCES_MODE")


def parse_sources_mode(raw: Optional[str]) -> tuple[int, bool]:
    """(режим, значение_корректно). Пустое/не заданное -> (SOURCES_MIX, True);
    мусор -> (SOURCES_MIX, False)."""
    if raw is None or not raw.strip():
        return SOURCES_MODE_DEFAULT, True
    v = raw.strip()
    if v in {str(m) for m in SOURCES_MODE_NAMES}:
        return int(v), True
    return SOURCES_MODE_DEFAULT, False


SOURCES_MODE, _SOURCES_MODE_VALID = parse_sources_mode(_SOURCES_MODE_RAW)

# Окно вступления, сек: сегмент, начало которого строго раньше, - только стоковое видео,
# без архива и без фото-запасного; пустой результат - пропуск. Имя INTRO_SECONDS - то же, что в select_coverage.py.
DEFAULT_INTRO_SECONDS = 1200.0


def intro_seconds_from_env(raw: Optional[str]) -> float:
    """Разбор INTRO_SECONDS: пусто - DEFAULT_INTRO_SECONDS; не число или отрицательное - предупреждение
    и значение по умолчанию (молчаливых подстановок нет)."""
    if raw is None or not raw.strip():
        return DEFAULT_INTRO_SECONDS
    try:
        v = float(raw)
    except ValueError:
        logging.warning("INTRO_SECONDS=%r не число - берётся %s.", raw, DEFAULT_INTRO_SECONDS)
        return DEFAULT_INTRO_SECONDS
    if not math.isfinite(v) or v < 0:
        logging.warning("INTRO_SECONDS=%r должно быть неотрицательным числом - берётся %s.", raw, DEFAULT_INTRO_SECONDS)
        return DEFAULT_INTRO_SECONDS
    return v


INTRO_SECONDS = intro_seconds_from_env(os.environ.get("INTRO_SECONDS"))

# Режим медиа (env MEDIA_MODE): 1 = смешанный, 2 = только видео, 3 = только фото.
# Читается ОДИН раз в amain (parse_media_mode) и дальше лежит в Context.media_mode.
MEDIA_MODE_DEFAULT = 1
MEDIA_MODE_NAMES = {1: "смешанный", 2: "только видео", 3: "только фото"}


def parse_media_mode(raw: Optional[str]) -> int:
    """Чистая функция. None/пусто -> 1; "1"/"2"/"3" (пробелы по краям игнорируются) -> число;
    любое другое значение -> ValueError с сообщением по-русски (вызывающий останавливает работу)."""
    if raw is None or not raw.strip():
        return MEDIA_MODE_DEFAULT
    v = raw.strip()
    if v in ("1", "2", "3"):
        return int(v)
    raise ValueError(
        f"MEDIA_MODE={raw!r} недопустим: ожидается 1 (смешанный), 2 (только видео), "
        "3 (только фото) или пустое значение (= 1)."
    )


# Ранний фильтр по длительности видео (до CLIP). Мягкий: отсеивается только то, что ЯВНО короче
# min_duration - DURATION_TOLERANCE_SECONDS; строгая проверка по реальному файлу - в download.py.
DURATION_TOLERANCE_SECONDS = 1.0
DURATION_FILTER_SITES = ("pexels", "pixabay")  # только у них duration есть в ответе поиска


def parse_duration_seconds(raw: Any) -> Optional[float]:
    """Чистая функция. Секунды как float или None, если значение неизвестно/мусор: нет поля,
    не число (в т.ч. строка и bool), NaN/inf, ноль или отрицательное."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    d = float(raw)
    if not math.isfinite(d) or d <= 0:
        return None
    return d


def duration_verdict(raw: Any, min_duration: float) -> str:
    """Чистая функция. "reject" - явно короче (d < min_duration - 1.0); "keep" - подходит или
    попадает в зону неопределённости (граница включительно); "unknown" - длительность неизвестна
    (кандидат НЕ отсеивается)."""
    d = parse_duration_seconds(raw)
    if d is None:
        return "unknown"
    if d < float(min_duration) - DURATION_TOLERANCE_SECONDS:
        return "reject"
    return "keep"


MIN_DURATIONS_FILENAME = "min_durations.json"


def build_min_durations(segments: Sequence["SegmentSpec"], *, found: Collection[int]) -> dict:
    """Чистая функция. {"номер": float} только для сегментов, у которых type == "video", нет skip и
    номер входит в found (= номера, реально записанные в итоговый links.txt); по возрастанию номера;
    значение min_duration без изменений. Раньше found не было: в файл попадали ВСЕ видео-сегменты
    requests.json, в том числе не найденные (они в missing.txt и ссылки не имеют).
    Найденное видео без min_duration -> ValueError."""
    found_set = set(found)
    out: dict = {}
    for sg in sorted(segments, key=lambda x: x.index):
        if sg.type != "video" or sg.skip or sg.index not in found_set:
            continue
        if sg.min_duration is None:
            raise ValueError(
                f"Сегмент {sg.index}: type=video, но в requests.json нет min_duration - "
                "min_durations.json не может быть записан (подстановка значения не делается)."
            )
        out[str(sg.index)] = float(sg.min_duration)
    return out


def min_durations_path(links_output: str) -> str:
    """min_durations.json кладётся в тот же каталог, что и links.txt."""
    return os.path.join(os.path.dirname(os.path.abspath(links_output)), MIN_DURATIONS_FILENAME)


def write_json_atomic(path: str, obj: Any) -> None:
    """UTF-8, временный файл рядом + os.replace (читатель не увидит недописанный файл)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def write_min_durations(
    links_output: str, segments: Sequence["SegmentSpec"], *, found: Collection[int],
) -> str:
    """Пишет min_durations.json (пустой объект {}, если подходящих видео-сегментов нет).
    found - номера из итогового links.txt; segments - с ИТОГОВЫМ типом. Возвращает путь."""
    path = min_durations_path(links_output)
    write_json_atomic(path, build_min_durations(segments, found=found))
    return path
_WM_BLOCKLIST_ENV = os.environ.get("SEARCH_WIKIMEDIA_BLOCKLIST")
WIKIMEDIA_BLOCKLIST_WORDS: tuple = (
    _DEFAULT_WM_BLOCKLIST if _WM_BLOCKLIST_ENV is None
    else tuple(w.strip().lower() for w in _WM_BLOCKLIST_ENV.split(",") if w.strip())
)

CLIP_MODEL_NAME = os.environ.get("SEARCH_CLIP_MODEL", "ViT-B-32-quickgelu")
CLIP_PRETRAINED = os.environ.get("SEARCH_CLIP_PRETRAINED", "openai")
CLIP_CONCURRENCY = int(os.environ.get("SEARCH_CLIP_CONCURRENCY", 2))

SEMAPHORE_DEFAULTS = {
    "pexels": int(os.environ.get("SEARCH_SEM_PEXELS", 5)),
    "pixabay": int(os.environ.get("SEARCH_SEM_PIXABAY", 5)),
    "wikimedia": int(os.environ.get("SEARCH_SEM_WIKIMEDIA", 10)),
    "nasa": int(os.environ.get("SEARCH_SEM_NASA", 10)),
    "loc": int(os.environ.get("SEARCH_SEM_LOC", 10)),
}
GLOBAL_SEGMENT_CONCURRENCY = int(os.environ.get("SEARCH_GLOBAL_CONCURRENCY", 40))

# Отдельный от семафора механизм - см. докстринг модуля, раздел "Третье"/"Четвёртое"
# допущение. Официальный лимит LOC - 20 запросов/мин у JSON/YAML API, час блокировки
# при превышении (working-within-limits). Умолч. 3.2с (~18.75/мин, ~6% запас от потолка,
# намеренно округлено В БОЛЬШУЮ сторону от математических 3.158с=5% запаса - см. подробное
# обоснование выше в SEARCH_LOC_MIN_INTERVAL_SECONDS).
LOC_MIN_INTERVAL_SECONDS = float(os.environ.get("SEARCH_LOC_MIN_INTERVAL_SECONDS", 3.2))

# ---------------------------------------------------------------------------
# Раунд 8 - отдельный лимитер для LOC-превью (fetch_preview_bytes), подтверждено
# официальной документацией, та же методика расчёта, что и в download.py.
#
# LOC_MIN_INTERVAL_SECONDS выше применяется ТОЛЬКО к search_loc (запрос к
# www.loc.gov/search/ - JSON/YAML API, лимит 20/мин). Превью-картинки кандидатов для
# CLIP-скоринга (fetch_preview_bytes, cand.preview_url) физически отдаются с
# tile.loc.gov/storage-services/... - той же самой категории "Media content", для
# которой официальная документация (https://www.loc.gov/apis/json-and-yaml/working-within-limits/)
# даёт отдельный, гораздо менее строгий лимит 150 запросов/мин (в 7.5 раза больше).
#
# ВАЖНО: до этой правки fetch_preview_bytes НЕ имела вообще НИКАКОГО интервального
# ограничения для LOC (только общий SEARCH_SEM_LOC=10 конкурентности через
# site_semaphores, да и то он реально применяется лишь внутри http_get_json - у самой
# fetch_preview_bytes семафора нет вовсе, ни общего, ни LOC-специфичного). Проверка
# на глаз (без реального прогона - сеть в этом окружении недоступна) показывает, что
# полагаться на "и так маловероятно" здесь нельзя: score_candidates обрабатывает
# кандидатов одного сегмента строго последовательно (простой for-await, без gather),
# но РАЗНЫЕ сегменты идут параллельно до GLOBAL_SEGMENT_CONCURRENCY=40 штук
# одновременно - т.е. реальная пиковая конкурентность LOC-превью зависит от того,
# сколько из этих 40 параллельных сегментов одновременно попали на LOC-кандидата, а
# не от SEARCH_SEM_LOC=10 (та цифра к превью не относится вообще). Это не подтверждено
# логами прогона (их нет), поэтому решение - не гадать, а добавить лимитер той же
# методикой, что и в LOC_FILE_MIN_INTERVAL_SECONDS из download.py: дешевле стоит
# лишних 0.45с на превью, чем рисковать часовым баном IP по недоказанному допущению.
#
# Конкурентность SEARCH_SEM_LOC=10 (используется в http_get_json для search_loc) не
# трогаем - она ограничивает другой запрос (сам поиск, не превью) и решает свою,
# независимую задачу, как и для wikimedia в download.py (интервал + конкурентность
# — два независимых ограничения, оба могут быть нужны одновременно).
LOC_PREVIEW_MIN_INTERVAL_SECONDS = float(
    os.environ.get("SEARCH_LOC_PREVIEW_MIN_INTERVAL_SECONDS", 0.45)
)
# 0.45с (~133 запроса/мин, ~11% запас от официального потолка 150/мин).

