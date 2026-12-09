import unittest

from inference_black_box.loopback_probe import exercise
from inference_black_box.transport_report import render


class TransportReportTest(unittest.TestCase):
    def test_real_loopback_report_retains_partial_response_evidence(self):
        content = render(exercise())
        self.assertIn("<strong>5/6</strong> received visible text", content)
        self.assertIn("<strong>1/6</strong> completed", content)
        self.assertIn(
            '<tr id="short-after-stop"><th scope="row">'
            'Text and stop; body shorter than declared</th>'
            '<td>Yes</td><td>No</td><td><code>transport_error</code>',
            content,
        )
        self.assertIn('<tr id="busy">', content)
        self.assertNotIn("café", content)
        self.assertNotIn("completion_ms", content)

    def test_render_excludes_wall_clock_variation(self):
        first = exercise()
        second = exercise()
        second["requests"]["ok"]["first_visible_ms"] = 110
        second["requests"]["ok"]["completion_ms"] = 222
        self.assertEqual(render(first), render(second))
