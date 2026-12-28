"""Language switching must not change animation data, filenames or timing."""
import re
import unittest
from unittest.mock import patch
from BVM.mha_reference import localization as loc


class DisplayLanguage(unittest.TestCase):
    def setUp(self):
        state = patch.object(loc, '_STATE', {'code':'en','windows':[]})
        state.start()
        self.addCleanup(state.stop)

    def test_application_and_installer(self):
        self.assertEqual(loc.tr('Захват'), 'Capture')
        self.assertEqual(loc.tr('Пример'), 'Sample')
        self.assertEqual(loc.tr('Результаты'), 'Results')
        self.assertEqual(loc.tr('Перенести на новый слой'), 'Transfer to new layer')
        self.assertEqual(loc.tr('Установить'), 'Install')
        self.assertEqual(loc.tr('Language'), 'Language')
        self.assertEqual(loc.tr('Вероятная опора на левую ногу'), 'Likely left foot support')
        self.assertEqual(loc.tr('Вероятная опора на правую ногу'), 'Likely right foot support')
        self.assertEqual(loc.tr('У пола · контакт не подтверждён'), 'Near floor · contact uncertain')
        self.assertEqual(loc.tr('Проверка  ·  BVM-Core-1.zip'), 'Verifying  ·  BVM-Core-1.zip')
        self.assertEqual(loc.tr('1.71 ГБ'), '1.71 GB')

    def test_language_change_is_reversible(self):
        source = 'Кадры 0–174 · 175 поз · 29.970 fps'
        expected = 'Frames 0–174 · 175 poses · 29.970 fps'
        self.assertEqual(loc.tr(source),expected)
        loc._STATE['code']='ru'
        self.assertEqual(loc.tr(source),source)
        self.assertEqual(loc.tr('Language'),'Language')
        loc._STATE['code']='en'
        self.assertEqual(loc.tr(source),expected)

    def test_formatted_feedback(self):
        self.assertEqual(loc.tr('Сейчас работает BVM 0.50.37-beta15'), 'Now running BVM 0.50.37-beta15')
        self.assertEqual(loc.tr('Работает BVM 0.50.37-beta15. Готова версия 0.50.37-beta16'),
                         'Running BVM 0.50.37-beta15. Version 0.50.37-beta16 is ready.')
        self.assertEqual(loc.tr('Видео 45  ·  Maya 37'),'Video 45  ·  Maya 37')
        self.assertEqual(loc.tr('Проверьте левое колено на кадре 37 Maya. '),
                         'Check the left knee at Maya frame 37. ')
        self.assertEqual(loc.tr('Захват готов   ·   1:12'),'Capture ready   ·   1:12')
        self.assertEqual(loc.tr('Кадры 1–140'),'Frames 1–140')
        self.assertEqual(loc.tr('  ·  этап 0:04  ·  можно отменить'),
                         '  ·  stage 0:04  ·  can cancel')

    def test_support_notes_remain_readable_inside_the_layer_summary(self):
        self.assertEqual(loc.tr('Больше веса слева'),'More weight on the left foot')
        self.assertEqual(loc.tr('Установить и открыть BVM'),'Install and open BVM')
        self.assertEqual(loc.tr('Скачать 4.61 ГБ  ·  Свободное место для установки 10.3 ГБ'),
                         'Download 4.61 GB  ·  Free space required 10.3 GB')
        self.assertEqual(loc.tr('Загрузка Модели захвата  ·  0.25 / 3.75 ГБ'),
                         'Downloading Capture models  ·  0.25 / 3.75 GB')
        suffix='Параметры считаются от первого переноса. Отмена в Maya — Ctrl+Z.'
        for message,translation in (
            ('Уточнено распределение веса. ','Adjusted weight distribution. '),
            ('Постановка стоп уточнена по движению коленей. ',
             'Adjusted foot placement using knee motion. ')):
            self.assertEqual(loc.tr(message+suffix),translation+loc.tr(suffix))

    def test_file_paths_and_rig_names(self):
        for value in [r'D:\Видео\Пример\Захват.mp4','D:/Видео/Пример.mov','|Персонаж|Поза|Захват']:
            self.assertEqual(loc.tr(value),value)

    def test_all_format_arguments_are_preserved(self):
        for source,target in loc._EN.items():
            with self.subTest(source=source):
                self.assertEqual(loc._FIELD.findall(source),loc._FIELD.findall(target))
                self.assertIsNone(re.search('[а-яА-ЯёЁ]',target))
                self.assertEqual(loc.tr(source),target)
