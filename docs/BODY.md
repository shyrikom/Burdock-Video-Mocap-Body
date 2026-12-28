# Body in Maya · 0.50.37-beta26

[Windows download](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta26/BVM-Body-Windows.zip) · [Quick guide](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta26/BVM-Quick-Guide-EN.mp4) · [Русский](#русский)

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

**Hands and props.** Keep finger transfer enabled. Use **Grip R → Handle** for a tool in the character’s right hand, or **Auto** for a free hand. To change the grip during a shot, highlight a time range, choose **Results → Grip on range…** and create a finger layer. **Open hand** releases the grip. Check your finger mapping first. A grip sets finger poses and does not constrain a prop.

**Reading support.** With floor contacts active in Motion, the transfer estimates which foot bears more weight and when the body is airborne or supported by a hand or knee. The tracks show the source estimate. **Likely** marks a recovered pivot or landing on the rig. **Near floor** means a contact could not be confirmed. The label reflects the initial transfer to the selected layer. Editing keys or mixing other layers can change the visible pose. Real pressure, the mass of objects and the motion of fully hidden limbs remain uncertain. Review turns, intentional slides and landings from multiple angles.

**Trouble with a shot?** Include the BVM and Maya versions, rig type, scene fps, frame range and expected result. Use the path-free summary in **Log**. Review it before sharing. Leave out confidential footage, scenes and full logs. [Report an issue](https://github.com/shyrikom/Burdock-Video-Mocap-Body/issues/new?template=animation-feedback.md) · [Updates and rollback](updates.md)

## Русский

[Скачать для Windows](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta26/BVM-Body-Windows.zip) · [Посмотреть инструкцию](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta26/BVM-Quick-Guide-RU.mp4)

**Установка.** Распакуйте ZIP в постоянную папку с правом записи, например `D:\BVM`. Перетащите **INSTALL_BVM.py** в окно проекции Maya. Нажмите **Install and open BVM**. Переключить язык можно вверху окна через **Language → Русский**. В следующий раз откройте BVM с полки **Burdock**.

Для установки нужно 10,3 ГБ свободного места, с ускорением NVIDIA — 14,6 ГБ. Оставьте дополнительное место для захватов. Файлы загрузятся автоматически. Если связь прервалась, запустите установщик из той же папки и продолжите загрузку. Если не установилось ускорение, можно начать на CPU и позже повторить попытку в разделе **Компоненты**.

1. Откройте копию сцены с осью Y вверх. Выделите главный контрол персонажа или корневую кость скелета. На вкладке **Захват** нажмите **Подключить выделенное** и проверьте **Каналы**.
2. Откройте видео и отметьте отрезок без склеек клавишами **I** и **O**. Если в кадре несколько человек, обведите нужного рамкой.
3. Выберите **Движение** и задайте **Начало в Maya**. Оставьте включёнными **Контакт с полом** и **Перенести сразу после захвата**. Нажмите **Перенести на новый слой**.
4. На вкладке **Результаты** выберите слой, включите **Следовать за Maya** и прокрутите время. Сравните положение тела и стоп спереди и сбоку. Кнопка **Сравнить без слоя** временно отключает перенос. Вес слоя регулирует смешивание с вашей анимацией.
5. Настройте сглаживание, сдвиг по полу и переходы. Нажмите **Применить к слою**. Для работы с готовым захватом выберите **Результаты → Открыть захват…**. Заново обрабатывать видео не нужно.

**Встроенный пример.** Откройте `Examples/Demo_Humanoid.ma`, нажмите **Пример**, задайте начало на кадре 1 и нажмите **Перенести на новый слой**. Бег на кадрах 0–45 исходника с частотой 25 кадр/с займёт кадры 1–44 в Maya при 24 кадр/с.

**Свой риг.** Для незнакомых имён выделите общую группу костей и контролов, откройте **Профиль…** и проверьте соответствия. Назначьте недостающие кости и доступные для записи FK-контролы. Включите FK и запомните нейтральную A- или T-позу. Для полностью IK-рига может потребоваться отдельный адаптер.

**Кисти и реквизит.** Включите **Переносить пальцы**. Для предмета в правой руке персонажа выберите **Хват П → Рукоять**. Для свободной руки оставьте **По видео**. Чтобы изменить хват в середине движения, выделите кадры на шкале Maya и выберите **Результаты → Хват на отрезке…**. Поза **Раскрыть кисть** разжимает пальцы. Проверьте соответствия фаланг. Привязкой самого предмета управляет аниматор.

**Опора.** При переносе движения с контактом с полом BVM оценивает смену опорной ноги, полёт, опору на кисть или колено. Дорожки показывают исходную оценку. «Вероятная опора» означает, что BVM восстановил поворот на стопе или приземление на риге. «У пола» означает, что контакт не подтверждён. Подсказка относится к первому переносу на выбранный слой. Правки ключей и другие слои могут изменить позу. По одному видео нельзя точно измерить давление на стопы, вес предметов или движение полностью скрытой руки. Проверьте повороты, скольжение и приземления с разных ракурсов.

**Если что-то пошло не так.** Укажите версии Maya и BVM, риг, частоту кадров, проблемный отрезок и ожидаемый результат. В разделе **Журнал** можно скопировать сводку без путей и имён файлов. Перед публикацией проверьте текст. Не прикладывайте рабочие сцены, закрытые видео и полные журналы. [Сообщить о проблеме](https://github.com/shyrikom/Burdock-Video-Mocap-Body/issues/new?template=animation-feedback.md)
