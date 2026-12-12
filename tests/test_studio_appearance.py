"""Check readonly combobox colors in the actual Tk theme."""
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import unittest

import studio


class StudioAppearanceTests(unittest.TestCase):
    def test_switching_menu_language_keeps_the_current_layer_and_selection(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory(dir=Path("test-output").resolve()) as workspace:
            app = studio.Studio(root, workspace)
            app.selection_span = studio.SampleSpan(10, 50)
            app.language.set("English")
            root.update_idletasks()
            english_zoom_width = app.vzoom_reset_button.winfo_reqwidth()
            self.assertEqual(app.open_button.cget("text"), "Open audio")
            self.assertEqual(app.layer_box.get(), "Spectrogram")
            app.language.set("简体中文")
            root.update_idletasks()
            self.assertGreater(app.vzoom_reset_button.winfo_reqwidth(), english_zoom_width)
            self.assertEqual(app.open_button.cget("text"), "打开音频")
            self.assertEqual(app.inspector.tab(app.inspector.tabs()[1], "text"), "区域")
            self.assertEqual(app.layer.get(), "Espectrograma")
            self.assertEqual(app.selection_span, studio.SampleSpan(10, 50))
            app.language.set("Português")
            self.assertEqual(app.open_button.cget("text"), "Abrir áudio")

    def test_workspace_resizes_and_keeps_editing_actions_in_inspector(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory(dir=Path('test-output').resolve()) as workspace:
            app = studio.Studio(root, workspace)
            self.assertEqual([app.inspector.tab(tab, 'text') for tab in app.inspector.tabs()],
                             ['Tratamento', 'Regiões', 'Marcadores'])
            app._resize_plots(920, 176)
            self.assertEqual((app.plot_width, app.plot_height), (920, 176))
            self.assertEqual(int(app.overview_canvas.cget('width')), 920)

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
