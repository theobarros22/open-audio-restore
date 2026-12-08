"""Check readonly combobox colors in the actual Tk theme."""
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import unittest

import studio


class StudioAppearanceTests(unittest.TestCase):
    def test_readonly_combobox_is_readable(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory(dir=Path('test-output').resolve()) as workspace:
            studio.Studio(root, workspace)
            style = ttk.Style(root)
            background = style.lookup('TCombobox', 'fieldbackground', ('readonly',))
            foreground = style.lookup('TCombobox', 'foreground', ('readonly',))
            def luminance(color):
                values = root.winfo_rgb(color)
                values = [x / 65535 for x in values]
                values = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in values]
                return .2126 * values[0] + .7152 * values[1] + .0722 * values[2]
            lighter, darker = sorted((luminance(background), luminance(foreground)), reverse=True)
            self.assertGreaterEqual((lighter + .05) / (darker + .05), 4.5)
