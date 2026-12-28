"""Only a stalled initial open may be retried automatically."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

try:
    from BVM.mha_reference.video_preview import VideoReader
except ImportError:
    VideoReader = None


@unittest.skipUnless(VideoReader, 'Qt bindings in Maya')
class StartupTimeout(unittest.TestCase):
    def reader(self):
        return SimpleNamespace(process=Mock(), in_flight=1, wanted=17, source='take.mp4',
                               metadata=None, _retried=False, stop=Mock(), request=Mock(), fail=Mock())

    def test_single_retry_of_latest_frame(self):
        r = self.reader()
        VideoReader._timeout(r)
        r.stop.assert_called_once_with(clear=False, keep_waiting=True)
        r.request.assert_called_once_with('take.mp4', 17, r.process.processEnvironment.return_value)
        self.assertTrue(r._retried)
        r.fail.assert_not_called()
        VideoReader._timeout(r)
        r.fail.assert_called_once()
        self.assertEqual(r.request.call_count, 1)

    def test_cancel_and_navigation_never_relaunch(self):
        for attr, value in [('in_flight', None), ('process', None), ('metadata', {'count': 20})]:
            r = self.reader()
            setattr(r, attr, value)
            VideoReader._timeout(r)
            r.request.assert_not_called()
            self.assertEqual(r.fail.call_count, int(attr == 'metadata'))
