# Body in Maya · 0.50.37-beta27

[Windows download](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Body-Windows.zip) · [Quick guide](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Quick-Guide-EN.mp4) · [Русский](#русский)

## Install once

Extract the Windows ZIP to a short writable path such as `D:\BVM`. Keep the folder in place. Drag **INSTALL_BVM.py** into the Maya viewport. Select **Install and open BVM**. The **Burdock** shelf opens BVM next time. Switch between English and Russian with **Language** at the top of the window.

Allow 10.3 GB of free space for CPU setup or 14.6 GB with NVIDIA acceleration, plus room for your work. **Local files…** is optional. Setup verifies the required downloads automatically. If interrupted, run the installer from the same directory to reuse verified files. If GPU setup fails, open BVM on CPU and retry acceleration later under **Components**. See [component terms and hosts](../NOTICES.md) for network access.

## Transfer a performance

1. Work on a copy of a Y-up scene. Select the character's main control, or the root joint for a bare skeleton. In **Capture**, click **Connect selection**. Confirm the intended character and inspect **Channels**.
2. Choose **Open video…**. Mark a continuous shot with **I** and **O**. If more than one person appears, draw a box around the performer. Keep the feet and head in frame when possible.
3. Choose **Motion** and set **Maya start**. Leave **Ground contact** and **Transfer after capture** enabled for a normal transfer. Click **Transfer to new layer**.
4. In **Results** select the layer and enable **Follow Maya**. Scrub the timeline and check the pose in the front and side views. Compare the ankle contact tracks with the support label under the video. Use **Compare without layer** to see the original. Layer weight controls the blend with your animation.
5. Adjust smoothing, ground offset or transitions, then click **Apply to layer**. Refine individual keys in Maya. A saved capture is reusable with **Results → Open capture…**. Set a new start frame before transferring again.

**Try a saved performance.** Open `Examples/Demo_Humanoid.ma`, choose **Sample**, set frame 1 and click **Transfer to new layer**. At 24 fps the run occupies frames 1–44 in Maya. The video uses frames 0–45 at 25 fps.

**Custom rigs.** Howler, AdvancedSkeleton, MHA and supported humanoid joint names have detection paths. For a custom rig select a common group containing controls and joints, open **Profile…**, review the mapping, assign missing joints and writable FK controls, enable FK and capture the neutral A or T pose. A driven joint is not a writable control. IK-only rigs may require an adapter.

**Animated skeleton without a bind pose.** When BVM opens a filled-in profile, check the mapping and put the character in its actual neutral A or T pose. Click **Store neutral**, then **Apply profile**. If you do not have a neutral pose, use **Create animated skeleton** to work with the capture separately.

**Hands and props.** Keep finger transfer enabled. Use **Grip R → Handle** for a tool in the character’s right hand, or **Auto** for a free hand. To change the grip during a shot, highlight a time range, choose **Results → Grip on range…** and create a finger layer. **Open hand** releases the grip. Check your finger mapping first. A grip sets finger poses and does not constrain a prop.

**Reading support.** With floor contacts active in Motion, the transfer estimates which foot bears more weight and when the body is airborne or supported by a hand or knee. The tracks show the source estimate. **Likely** marks a recovered pivot or landing on the rig. **Near floor** means a contact could not be confirmed. The label reflects the initial transfer to the selected layer. Editing keys or mixing other layers can change the visible pose. Real pressure, the mass of objects and the motion of fully hidden limbs remain uncertain. Review turns, intentional slides and landings from multiple angles.

## Recover a take

A capture can finish even when Maya cannot put the keys on your rig. Open **Results → Open capture…** and select `result.json`. Keep the full `result` folder. You can reuse the capture without processing the video again.

- For an AdvancedSkeleton rig, select **Main**. For a bare humanoid, select its root or hips. If a group contains several characters, choose one in the list. A `MHA_Ref_…` group is a SOMA preview.
- Click **Transfer to new layer**. Look for a `BVM_…` layer and check its keys. If foot locking fails, **Transfer without foot locking** keeps the motion and leaves the feet for manual cleanup.
- For manual retargeting set **Maya start** and click **Create animated skeleton**. A saved Body take creates an independent `BVM_Take_…` hierarchy with `Hips` and keyed joints, including the available finger data. The timing follows the source, so some keys may fall between frames. Use the hierarchy as the source for your retargeter. **Ctrl+Z** removes it. Your mesh and skin weights stay as they were.
- If BVM stops at the rig check before processing, choose **Capture to a separate skeleton**. That choice applies to this take only.
- If no rig is ready, click **Capture motion**, then **Results → Create animated skeleton**. This requires saved joint data. A capture that stopped before pose estimation has no movement to recover.

## Optional error reports

After an error, click **Review report → Send report**. BVM displays a receipt when the service accepts it. **Log → Automatically send reports for new errors** is off by default and can be switched off at any time. If offline, copy the report in **Log**.

Only the BVM developer can read the collected reports. BVM sends the app and Maya versions, action, mode, rig type, error and joint category, component and code line, device types, clip length bucket, floor and calibration flags. It excludes names, paths, footage, scenes, raw messages and logs. The service shows reports for 60 days and purges expired entries on new submissions. [Service](https://burdock-body-reports.vibrantokapi8.chatgpt.site) · [Updates and rollback](updates.md)

## Русский

[Скачать для Windows](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Body-Windows.zip) · [Посмотреть инструкцию](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Quick-Guide-RU.mp4)

**Установка.** Распакуйте ZIP в постоянную папку с правом записи, например `D:\BVM`. Перетащите **INSTALL_BVM.py** в окно проекции Maya. Нажмите **Install and open BVM**. Переключить язык можно вверху окна через **Language → Русский**. В следующий раз откройте BVM с полки **Burdock**.

Для установки нужно 10,3 ГБ свободного места, с ускорением NVIDIA — 14,6 ГБ. Оставьте дополнительное место для захватов. Файлы загрузятся автоматически. Если связь прервалась, запустите установщик из той же папки и продолжите загрузку. Если не установилось ускорение, можно начать на CPU и позже повторить попытку в разделе **Компоненты**.

1. Откройте копию сцены с осью Y вверх. Выделите главный контрол персонажа или корневую кость скелета. На вкладке **Захват** нажмите **Подключить выделенное** и проверьте **Каналы**.
2. Откройте видео и отметьте отрезок без склеек клавишами **I** и **O**. Если в кадре несколько человек, обведите нужного рамкой.
3. Выберите **Движение** и задайте **Начало в Maya**. Оставьте включёнными **Контакт с полом** и **Перенести сразу после захвата**. Нажмите **Перенести на новый слой**.
4. На вкладке **Результаты** выберите слой, включите **Следовать за Maya** и прокрутите время. Сравните положение тела и стоп спереди и сбоку. Кнопка **Сравнить без слоя** временно отключает перенос. Вес слоя регулирует смешивание с вашей анимацией.
5. Настройте сглаживание, сдвиг по полу и переходы. Нажмите **Применить к слою**. Для работы с готовым захватом выберите **Результаты → Открыть захват…**. Заново обрабатывать видео не нужно.

**Встроенный пример.** Откройте `Examples/Demo_Humanoid.ma`, нажмите **Пример**, задайте начало на кадре 1 и нажмите **Перенести на новый слой**. Бег на кадрах 0–45 исходника с частотой 25 кадр/с займёт кадры 1–44 в Maya при 24 кадр/с.

**Свой риг.** Для незнакомых имён выделите общую группу костей и контролов, откройте **Профиль…** и проверьте соответствия. Назначьте недостающие кости и доступные для записи FK-контролы. Включите FK и запомните нейтральную A- или T-позу. Для полностью IK-рига может потребоваться отдельный адаптер.

**Скелет с анимацией без сохранённой bind-позы.** Когда откроется заполненный профиль, проверьте соответствия и поставьте персонажа в исходную нейтральную A- или T-позу. Нажмите **Запомнить нейтраль**, затем **Применить профиль**. Если нейтральной позы нет, используйте **Создать скелет с анимацией** для работы с захватом отдельно.

**Кисти и реквизит.** Включите **Переносить пальцы**. Для предмета в правой руке персонажа выберите **Хват П → Рукоять**. Для свободной руки оставьте **По видео**. Чтобы изменить хват в середине движения, выделите кадры на шкале Maya и выберите **Результаты → Хват на отрезке…**. Поза **Раскрыть кисть** разжимает пальцы. Проверьте соответствия фаланг. Привязкой самого предмета управляет аниматор.

**Опора.** При переносе движения с контактом с полом BVM оценивает смену опорной ноги, полёт, опору на кисть или колено. Дорожки показывают исходную оценку. «Вероятная опора» означает, что BVM восстановил поворот на стопе или приземление на риге. «У пола» означает, что контакт не подтверждён. Подсказка относится к первому переносу на выбранный слой. Правки ключей и другие слои могут изменить позу. По одному видео нельзя точно измерить давление на стопы, вес предметов или движение полностью скрытой руки. Проверьте повороты, скольжение и приземления с разных ракурсов.

### Если перенос прервался

Откройте **Результаты → Открыть захват…** и выберите `result.json`. Сохраните все файлы в папке `result`. Повторять распознавание готового захвата не нужно.

- На AdvancedSkeleton выделите **Main**, на обычном скелете — корневую кость или таз. Если в группе несколько персонажей, выберите нужного из списка. Группа `MHA_Ref_…` служит для предпросмотра SOMA.
- Нажмите **Перенести на новый слой**. Проверьте ключи на слое `BVM_…`. Если фиксация стоп сорвалась, можно выбрать **Перенести без фиксации стоп** и доработать контакты вручную.
- Для ручного ретаргета задайте **Начало в Maya** и нажмите **Создать скелет с анимацией**. BVM создаст отдельную иерархию `BVM_Take_…` от `Hips`, включая доступные данные пальцев. При разной частоте кадров ключи могут попадать между кадрами. Используйте скелет как источник движения. **Ctrl+Z** уберёт его целиком. Меш и веса скиннинга персонажа сохранятся.
- Если BVM остановится на проверке рига до обработки видео, выберите **Захватить на отдельный скелет**. Это решение действует только для текущего запуска.
- Можно начать без подключённого рига. Нажмите **Рассчитать захват SOMA**, затем **Результаты → Создать скелет с анимацией**. Если распознавание остановилось до сохранения поз, восстанавливать пока нечего.

### Отчёты об ошибках

Нажмите **Состав отчёта → Отправить отчёт**. При успешной доставке появится номер. В **Журнале** можно включить или выключить автоматическую отправку новых ошибок. По умолчанию она выключена. Без интернета отчёт можно скопировать из журнала.

Отчёты видит только автор BVM. Отправляются версии BVM и Maya, операция, режим, тип рига, коды ошибки и части тела, компонент и строка кода, типы вычислительных устройств, примерная длина отрезка, наличие пола и калибровки. Имена, пути, видео, сцены, текст исключений и журналы остаются на компьютере. Сервис показывает отчёты за 60 дней и удаляет просроченные записи при новых обращениях. [Обновление и откат](updates.md#русский)
