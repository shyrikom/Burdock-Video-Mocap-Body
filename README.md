# Burdock Video Mocap · Body

Turn a video into an editable Maya animation layer. Body estimates full-body motion and ground contact locally on Windows. The public beta is free to test.

**[Download for Windows x64](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Body-Windows.zip)** &nbsp; · &nbsp; [Release notes](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/tag/v0.50.37-beta27) &nbsp; · &nbsp; [SHA-256](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/SHA256.txt)

[English video guide](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Quick-Guide-EN.mp4) · [Видео на русском](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Quick-Guide-RU.mp4) · [Rig setup and controls](docs/BODY.md) · [По-русски](#русский)

![Burdock Video Mocap running in Maya](docs/quickstart.jpg)

### Start in Maya

1. Extract **BVM-Body-Windows.zip** to a permanent, writable directory such as `D:\BVM`. Use the Windows download above. GitHub’s automatic source ZIP lacks the retarget adapter and installation components.
2. Drag **INSTALL_BVM.py** into a Maya viewport and click **Install and open BVM**. Setup fetches the required files, checks them and opens the tool. No GitHub account is required. Reopen it from the **Burdock** shelf.
3. Open a copy of your character scene. Choose **Open video…**, set the range with **I** and **O**, select the main control or skeleton root and click **Connect selection**. Check **Channels**. Choose **Motion**, set **Maya start** and click **Transfer to new layer**.
4. Scrub in Maya with **Results → Follow Maya** enabled. Check support, the front and side views, and **Compare without layer**. Edit the keys in the Graph Editor or change the layer settings and click **Apply to layer**.

To try the bundled run, open `Examples/Demo_Humanoid.ma` in Maya. Click **Sample**, set **Maya start** to 1, then **Transfer to new layer**. At 24 fps, play frames 1–44. No recording is needed.

### Installation requirements

| Windows x64 | Initial download | Free space during setup |
| --- | ---: | ---: |
| CPU | 4.60 GB | 10.3 GB |
| With NVIDIA acceleration | 7.72 GB total | 14.6 GB |

Allow additional space for your clips and captures. You can add acceleration later in **Components**. If setup pauses, reopen the installer in the same folder and resume. Video files and rig data stay on your computer. Setup and update checks use the network. [Components, sources and terms](NOTICES.md)

Use a Y-up scene and Maya with Python 3.9 or later. Tested on Windows in Maya 2023 and 2025. Maya 2024 and 2026 still need verification. Maya 2019 is unsupported.

### Recover a saved take in beta 27

- Existing beta 26 users can click **Update BVM** and reopen Maya. Choose **Results → Open capture…** and select the saved `result.json`. Keep the files in its folder together.
- Select the character’s main control, click **Connect selection**, then **Transfer to new layer**. Check for a `BVM_…` layer. Beta 27 supports uniformly mirrored FK spaces and follows the actual limb joints on AdvancedSkeleton rigs with extra twist joints.
- For manual retargeting click **Create animated skeleton**. The independent hierarchy starts at `BVM_Take_…:Hips` on Body captures. Undo it in one step. **Add preview mesh** only shows the SOMA reference.

After an error, **Review report** shows the exact data before you send it. Automatic reporting is off by default. You can enable it under **Log**. [What gets sent](docs/BODY.md#optional-error-reports)

### What to check in motion

With **Ground contact** enabled, Body estimates support throughout the take and accounts for body motion when correcting depth. In **Results**, the support label follows the selected motion layer. Left and right refer to the character. A single camera cannot measure the mass of a prop or actual foot pressure. Fast turns, occlusion and intentional slides still need visual review.

**Update BVM** checks the public release channel. A background check offers newer versions when available. [Updating an earlier installation](docs/updates.md)

[Report a problem](https://github.com/shyrikom/Burdock-Video-Mocap-Body/issues/new?template=animation-feedback.md) · [Telegram](https://t.me/alexandr_repyakhov)

## Русский

**[Скачать BVM Body для Windows](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Body-Windows.zip)** · [Видеоинструкция](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Quick-Guide-RU.mp4) · [Настройка рига и работа со слоем](docs/BODY.md#русский)

1. Распакуйте архив целиком в короткий путь с правом записи, например `D:\BVM`. Перетащите **INSTALL_BVM.py** в окно проекции Maya. Нажмите **Install and open BVM**. Регистрация на GitHub не нужна.
2. Установщик сам загрузит и проверит компоненты. Для CPU нужно 10,3 ГБ свободного места, с ускорением NVIDIA — 14,6 ГБ. Вверху окна есть **Language → Русский**. В следующий раз открывайте BVM с полки **Burdock**.
3. Откройте копию сцены, выберите видео и поставьте границы клавишами **I** и **O**. Выделите главный контрол или корневую кость, нажмите **Подключить выделенное** и проверьте **Каналы**. В режиме **Движение** задайте начало в Maya и нажмите **Перенести на новый слой**.
4. Включите **Результаты → Следовать за Maya**. При прокрутке видно, на какую ногу опирается персонаж. Оценка учитывает движение тела и контакты с полом. Массу предметов и точную нагрузку на стопы по одному видео определить нельзя.

**Если захват уже готов**, нажмите **Update BVM**, перезапустите Maya и выберите **Результаты → Открыть захват… → result.json**. Выделите главный контрол, подключите его и перенесите движение на новый слой. Ориентир успешного переноса — слой `BVM_…`.

Для ручного ретаргета нажмите **Создать скелет с анимацией**. BVM создаст отдельные кости с ключами, сохранив риг и скиннинг персонажа. После ошибки можно проверить **Состав отчёта** и отправить его одной кнопкой. Автоотправка в **Журнале** по умолчанию выключена.

Для быстрой проверки откройте `Examples/Demo_Humanoid.ma`, нажмите **Пример**, поставьте начало в Maya на кадр 1 и нажмите **Перенести на новый слой**. При 24 кадр/с включите воспроизведение с 1-го по 44-й кадр.

[Сообщить о проблеме](https://github.com/shyrikom/Burdock-Video-Mocap-Body/issues/new?template=animation-feedback.md) · [Канал автора](https://t.me/alexandr_repyakhov) · [Условия тестирования](NOTICES.md)
