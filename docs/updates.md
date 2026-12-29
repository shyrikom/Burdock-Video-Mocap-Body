# BVM Body updates

**0.50.37-beta27** is available from **Update BVM** in public beta 26. Restart Maya after staging the update. Check for **beta27** in the title before opening a saved take. [Download the Windows kit](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Body-Windows.zip). If you have an earlier team build, install the public Windows kit in its own directory. Keep your original folder and captures. You can reopen a complete capture from **Results → Open capture…**.

- When BVM starts, a quiet background check looks for a newer version on the public **Burdock-Video-Mocap-Body** releases page. It shows an offer only when an update is found. You can also click **Update BVM**.
- After you confirm, BVM checks the release asset size, SHA-256 and archive contents before staging the application in a separate version directory. Finish any active transfer or capture before restarting BVM. Check the version in the window title.
- The small application update keeps the installed runtime, retarget adapter, examples and captures. A release requiring a new runtime, installer or adapter directs you to the full Windows download. **BVM-Update** by itself is for existing installations only.
- If a staged application will not open, close Maya and rename `BVM/.bvm-active` to `.bvm-active.disabled` in the kit. Reopen Maya and skip the update until a fix is available. This returns to the application in the original kit.

Video processing runs locally. The updater contacts GitHub over HTTPS for the repository and release metadata and downloads the approved asset. No login is required. A restricted connection or a GitHub API rate limit may delay an update. [All releases](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases)

## Русский

В публичной beta 26 нажмите **Update BVM** для установки **0.50.37-beta27**. После обновления перезапустите Maya и проверьте надпись **beta27** в заголовке BVM. Для перехода с закрытой тестовой версии установите [публичный комплект](https://github.com/shyrikom/Burdock-Video-Mocap-Body/releases/download/v0.50.37-beta27/BVM-Body-Windows.zip) в отдельную папку. Сохраните прежний комплект и захваты. Готовое движение можно открыть через **Результаты → Открыть захват…**.

При открытии BVM проверяет обновления в фоне. Уведомление появляется только для новой версии. Для ручной проверки нажмите **Обновить BVM**. После вашего подтверждения BVM проверит размер, SHA-256 и содержимое архива и установит его в отдельную папку версии. Дождитесь завершения активного захвата или переноса. Проверьте номер версии в заголовке окна.

Малое обновление сохраняет установленные компоненты, примеры и захваты. Если нужен новый комплект, BVM откроет страницу выпуска. Для возврата к исходной версии закройте Maya и переименуйте файл `BVM/.bvm-active` в `.bvm-active.disabled` в папке комплекта. Снова запустите Maya и пропустите обновление до исправления.

## Rebuilding the Windows kit

For a matching checkout and Windows release, use Python 3.11. Place the downloaded Windows ZIP in `previous` and choose an empty output directory.

```powershell
python -m unittest discover -s tests
python tools/build_body.py previous/BVM-Body-Windows.zip dist
python tools/build_update.py dist
```

The Windows builder takes the application from this checkout and reads only the reviewed resources listed in `tools/body_release.json` from the ZIP. It verifies their SHA-256 values. These resources include the isolated retarget adapter, numerical library, annotated sample, notices and guides. The installer fetches the larger runtime from the URLs listed in `BVM/components.json`. Run the Maya-specific tests with the host's `mayapy` and the numerical tests in a Python environment with the solver dependencies. Run the application update builder from a clean checkout. Keep test scenes and local captures outside the checkout.
