"""Tk workspace for the local audio editor."""

import tkinter as tk
from tkinter import ttk
from oar.studio_languages import LANGUAGES


BG = "#101418"
PANEL = "#191f25"
FIELD = "#222a32"
LINE = "#36434e"
INK = "#eef1f3"
MUTED = "#a9b7c2"
AMBER = "#f4bb72"
GREEN = "#9ed3bd"
PLOT = "#101820"


def _theme(window):
    style = ttk.Style(window)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10), background=BG, foreground=INK)
    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=INK)
    style.configure("Panel.TLabel", background=PANEL, foreground=INK)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED)
    style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"))
    style.configure("Section.TLabel", background=PANEL, font=("Segoe UI", 11, "bold"))
    style.configure("Mono.TLabel", foreground=MUTED, font=("Consolas", 10))
    style.configure("TButton", padding=(10, 6), background=FIELD, foreground=INK,
                    bordercolor=LINE, lightcolor=FIELD, darkcolor=FIELD, focusthickness=2,
                    focuscolor=AMBER)
    style.map("TButton", background=[("disabled", PANEL), ("pressed", LINE), ("active", "#303c47")],
              foreground=[("disabled", "#8797a4")], bordercolor=[("focus", AMBER)])
    style.configure("Nav.TButton", padding=(7, 4), width=0)
    style.configure("Panel.TButton", padding=(8, 4))
    style.configure("Accent.TButton", background=AMBER, foreground="#231a10",
                    bordercolor=AMBER, lightcolor=AMBER, darkcolor=AMBER, focuscolor="#231a10")
    style.map("Accent.TButton", background=[("disabled", PANEL), ("pressed", "#e1a45b"),
                                           ("active", "#ffd293")],
              foreground=[("disabled", "#8797a4")],
              bordercolor=[("disabled", LINE), ("focus", "#fff2d8")])
    for name in ("TEntry", "TCombobox"):
        style.configure(name, fieldbackground=FIELD, background=FIELD, foreground=INK,
                        arrowcolor=MUTED, insertcolor=INK, bordercolor=LINE,
                        lightcolor=FIELD, darkcolor=FIELD, padding=4)
        style.map(name, fieldbackground=[("readonly", FIELD), ("disabled", PANEL)],
                  foreground=[("disabled", "#8797a4"), ("readonly", INK)],
                  bordercolor=[("focus", AMBER)])
    style.configure("TCheckbutton", background=BG, foreground=INK, indicatorcolor=FIELD)
    style.map("TCheckbutton", background=[("active", BG)],
              indicatorcolor=[("selected", GREEN)])
    style.configure("TNotebook", background=PANEL, borderwidth=0, tabmargins=0,
                    bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL)
    style.configure("TNotebook.Tab", padding=(8, 5), background=FIELD, foreground=MUTED,
                    bordercolor=LINE, lightcolor=FIELD, darkcolor=FIELD, focuscolor=AMBER)
    style.map("TNotebook.Tab", background=[("selected", PANEL), ("active", "#303c47")],
              foreground=[("selected", INK)], bordercolor=[("focus", AMBER)])
    window.option_add("*TCombobox*Listbox.background", FIELD)
    window.option_add("*TCombobox*Listbox.foreground", INK)
    window.option_add("*TCombobox*Listbox.selectBackground", "#285445")
    window.option_add("*TCombobox*Listbox.selectForeground", INK)


def _row(parent, panel=False):
    frame = ttk.Frame(parent, style="Panel.TFrame" if panel else "TFrame")
    frame.pack(fill="x")
    return frame


def _button_row(parent, app, actions, *, panel=False):
    row = _row(parent, panel)
    for index, (name, label, command, style) in enumerate(actions):
        button = ttk.Button(row, text=label, command=command,
                            style="Panel.TButton" if panel and style == "TButton" else style)
        setattr(app, name, button)
        if panel:
            row.columnconfigure(index, weight=1, uniform="actions")
            button.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 4, 0))
        else:
            button.pack(side="left", padx=(0, 5))
    return row


def _fields(parent, fields):
    row = _row(parent, panel=True)
    for index, (label, variable) in enumerate(fields):
        row.columnconfigure(index, weight=1, uniform="fields")
        ttk.Label(row, text=label, style="PanelMuted.TLabel").grid(
            row=0, column=index, sticky="w", padx=(0 if index == 0 else 7, 0))
        ttk.Entry(row, width=6, textvariable=variable).grid(
            row=1, column=index, sticky="ew", padx=(0 if index == 0 else 7, 0), pady=(2, 0))
    return row


def build_workspace(app, *, width, overview_height, palettes, default_palette):
    window = app.window
    window.title("Open Audio Restore")
    window.configure(bg=BG)
    _theme(window)
    screen_width, screen_height = window.winfo_screenwidth(), window.winfo_screenheight()
    window.geometry(f"{min(1220, screen_width - 40)}x{min(800, screen_height - 70)}")
    window.minsize(840, 625)
    shell = ttk.Frame(window, padding=(16, 12))
    shell.pack(fill="both", expand=True)

    header = _row(shell)
    brand = tk.Canvas(header, width=36, height=36, highlightthickness=0, bg=PANEL)
    brand.pack(side="left", padx=(0, 10))
    for x, amplitude in enumerate((5, 9, 13, 7, 11, 5), 1):
        brand.create_line(3 + x * 4, 18 - amplitude, 3 + x * 4, 18 + amplitude,
                          fill=AMBER, width=2, capstyle="round")
    ttk.Label(header, text="Open Audio Restore", style="Title.TLabel").pack(side="left")
    actions = ttk.Frame(header)
    actions.pack(side="right")
    for name, label, command, style in (
        ("open_button", "Abrir áudio", app.choose, "TButton"),
        ("open_project_button", "Abrir projeto", app.open_project_dialog, "TButton"),
        ("save_project_button", "Salvar projeto", app.save_project_dialog, "TButton"),
        ("save_button", "Exportar WAV", app.export, "Accent.TButton"),
    ):
        button = ttk.Button(actions, text=label, command=command, style=style)
        setattr(app, name, button)
        button.pack(side="left", padx=(6, 0))

    source_row = _row(shell)
    app.filename = tk.StringVar(value="Nenhum áudio aberto")
    shown_filename = tk.StringVar()
    ttk.Label(source_row, textvariable=shown_filename, style="Muted.TLabel", width=32,
              anchor="w").pack(side="left", fill="x", expand=True, pady=(6, 9))
    for name, label, command in (("redo_button", "Refazer", app.redo),
                                 ("undo_button", "Desfazer", app.undo)):
        button = ttk.Button(source_row, text=label, command=command, style="Nav.TButton")
        setattr(app, name, button)
        button.pack(side="right", padx=(5, 0))
    app.export_mp4_button = ttk.Button(source_row, text="Exportar MP4", command=app.export_mp4_dialog)
    app.export_mp4_button.pack(side="right", padx=(5, 0))
    app.language = tk.StringVar(value=LANGUAGES[0])
    app.language_box = ttk.Combobox(source_row, textvariable=app.language, values=LANGUAGES,
                                    state="readonly", width=11)
    app.language_box.pack(side="right", padx=(4, 7))
    ttk.Label(source_row, text="Idioma", style="Muted.TLabel").pack(side="right")

    workspace = ttk.Frame(shell)
    workspace.pack(fill="both", expand=True, pady=(5, 8))
    workspace.columnconfigure(0, weight=1)
    workspace.rowconfigure(0, weight=1)
    editor = ttk.Frame(workspace)
    editor.grid(row=0, column=0, sticky="nsew", padx=(0, 13))
    side = ttk.Frame(workspace, style="Panel.TFrame", width=300, padding=10)
    side.grid(row=0, column=1, sticky="ns")
    side.pack_propagate(False)

    view_row = _row(editor)
    app.layer = tk.StringVar(value="Espectrograma")
    layer_keys = ("Espectrograma", "Waveform")
    layer_choice = tk.StringVar()
    app.layer_box = ttk.Combobox(view_row, textvariable=layer_choice, state="readonly", width=14)
    app.layer_box.pack(side="left", padx=(0, 6))

    def select_layer(_event):
        index = app.layer_box.current()
        if index >= 0:
            app.layer.set(layer_keys[index])
            app.on_layer_change()

    app.layer_box.bind("<<ComboboxSelected>>", select_layer)
    app.palette = tk.StringVar(value=default_palette)
    ttk.Label(view_row, text="Paleta", style="Muted.TLabel").pack(side="left", padx=(2, 4))
    app.palette_box = ttk.Combobox(view_row, textvariable=app.palette, values=palettes,
                                   state="readonly", width=9)
    app.palette_box.pack(side="left")
    app.palette_box.bind("<<ComboboxSelected>>", app.on_palette_change)
    for name, text, command in (("vzoom_reset_button", "V 1×", app.vertical_zoom_reset),
                                ("vzoom_in_button", "V +", app.vertical_zoom_in),
                                ("vzoom_out_button", "V −", app.vertical_zoom_out)):
        button = ttk.Button(view_row, text=text, width=-4, style="Nav.TButton", command=command)
        setattr(app, name, button)
        button.pack(side="right", padx=(4, 0))
    app.overview_frame = _row(editor)
    ttk.Label(app.overview_frame, text="Visão geral", style="Muted.TLabel").pack(
        anchor="w", pady=(6, 3))
    app.overview_canvas = tk.Canvas(app.overview_frame, width=width, height=overview_height,
                                    highlightthickness=0, bg=PLOT)
    app.overview_canvas.pack(fill="x")
    app.overview_canvas.bind("<ButtonPress-1>", app.on_overview_click)
    app.overview_canvas.bind("<B1-Motion>", app.on_overview_click)

    nav = _button_row(editor, app, (
        ("zoom_out_button", "Zoom −", app.zoom_out, "Nav.TButton"),
        ("zoom_in_button", "Zoom +", app.zoom_in, "Nav.TButton"),
        ("zoom_sel_button", "Zoom na seleção", app.zoom_selection, "Nav.TButton"),
        ("reset_zoom_button", "Ver tudo", app.reset_zoom, "Nav.TButton"),
        ("pan_left_button", "‹ Pan", app.pan_left, "Nav.TButton"),
        ("pan_right_button", "Pan ›", app.pan_right, "Nav.TButton"),
    ))
    nav.pack_configure(pady=(8, 6))
    app.ruler = tk.Canvas(editor, height=26, width=1, highlightthickness=0, bg=PANEL)
    app.ruler.pack(fill="x")
    app.plots_frame = ttk.Frame(editor, style="Panel.TFrame")
    app.plots_frame.pack(fill="both", expand=True)
    app.plots_frame.bind("<Configure>", app._schedule_plot_resize)
    app.axis_text = tk.StringVar()
    app.axis_label = ttk.Label(editor, textvariable=app.axis_text, style="Mono.TLabel")
    app.axis_label.pack(anchor="w", pady=(4, 0))

    app.inspector = ttk.Notebook(side)
    app.inspector.pack(fill="both", expand=True)
    treatment, regions, markers = (
        ttk.Frame(app.inspector, padding=(10, 8), style="Panel.TFrame") for _ in range(3)
    )
    tabs = ((treatment, "Tratamento"), (regions, "Regiões"), (markers, "Marcadores"))
    for tab, title in tabs:
        app.inspector.add(tab, text=title)
    app.inspector.enable_traversal()

    def section(parent, title, top=0):
        ttk.Label(parent, text=title, style="Section.TLabel").pack(anchor="w", pady=(top, 4))

    section(treatment, "Seleção")
    app.start, app.end = tk.StringVar(value="0"), tk.StringVar()
    _fields(treatment, (("Início (s)", app.start), ("Fim (s)", app.end)))

    section(treatment, "Voz IA (local)", 10)
    app.voice_limit_db = tk.StringVar(value="12")
    app.voice_mix = tk.StringVar(value="100")
    _fields(treatment, (("Limite (dB)", app.voice_limit_db), ("Mistura (%)", app.voice_mix)))
    _button_row(treatment, app, (
        ("voice_button", "Melhorar voz", app.voice_enhance, "Accent.TButton"),
    ), panel=True).pack_configure(pady=(4, 0))

    section(treatment, "Redução por perfil", 10)
    app.reduction_db = tk.StringVar(value="12")
    _fields(treatment, (("Redução (dB)", app.reduction_db),))
    _button_row(treatment, app, (
        ("process_button", "Reduzir ruído", app.process, "Accent.TButton"),
        ("cancel_button", "Cancelar", app.cancel_render, "TButton"),
    ), panel=True).pack_configure(pady=(4, 0))

    section(treatment, "Máscara espectral", 10)
    app.freq_low = tk.StringVar(value="100")
    app.freq_high = tk.StringVar(value="1000")
    app.mask_gain_db = tk.StringVar(value="-12")
    _fields(treatment, (("Mín. (Hz)", app.freq_low), ("Máx. (Hz)", app.freq_high),
                        ("Ganho (dB)", app.mask_gain_db)))
    _button_row(treatment, app, (("mask_button", "Aplicar máscara", app.apply_mask, "TButton"),),
                panel=True).pack_configure(pady=(4, 0))

    section(regions, "Trechos salvos")
    app.region_var = tk.StringVar()
    app.region_box = ttk.Combobox(regions, textvariable=app.region_var, state="readonly", width=20)
    app.region_box.pack(fill="x")
    app.region_box.bind("<<ComboboxSelected>>", lambda *_: app.refresh_buttons())
    for actions in (
        (("create_region_button", "Criar região", app.create_region, "TButton"),
         ("select_region_button", "Selecionar", app.select_region, "TButton")),
        (("play_region_button", "Ouvir região", app.play_region, "TButton"),
         ("export_region_button", "Exportar", app.export_region, "TButton")),
        (("rename_region_button", "Renomear", app.rename_region, "TButton"),
         ("delete_region_button", "Excluir", app.delete_region, "TButton")),
    ):
        _button_row(regions, app, actions, panel=True).pack_configure(pady=(7, 0))

    section(markers, "Pontos na linha do tempo")
    app.marker_box = ttk.Combobox(markers, state="readonly", width=20)
    app.marker_box.pack(fill="x")
    actions = (("marker_create", "Marcar cursor", app.create_marker, "TButton"),
               ("marker_jump", "Ir ao ponto", app.jump_marker, "TButton"),
               ("marker_rename", "Renomear", app.rename_marker, "TButton"),
               ("marker_delete", "Excluir", app.delete_marker, "TButton"))
    for pair in (actions[:2], actions[2:]):
        _button_row(markers, app, pair, panel=True).pack_configure(pady=(7, 0))
    app.marker_buttons = [getattr(app, name) for name, *_ in actions]

    footer = ttk.Frame(shell)
    footer.pack(side="bottom", fill="x", before=workspace)
    ttk.Separator(footer).pack(fill="x", pady=(1, 8))
    playback = _button_row(footer, app, (
        ("before_button", "Ouvir antes", lambda: app.play_selection("original"), "TButton"),
        ("after_button", "Ouvir depois", lambda: app.play_selection("treated"), "TButton"),
        ("residual_button", "Ouvir resíduo", lambda: app.play_selection("residual"), "TButton"),
        ("stop_button", "Parar", app.stop_playback, "TButton"),
    ))
    app.loop_playback = tk.BooleanVar(value=False)
    ttk.Checkbutton(playback, text="Loop", variable=app.loop_playback).pack(side="left", padx=6)
    app.status = tk.StringVar(value="Abra um WAV PCM de 16 bits.")
    shown_status = tk.StringVar()
    ttk.Label(footer, textvariable=shown_status, style="Muted.TLabel", wraplength=760).pack(
        anchor="w", pady=(6, 0))

    app.empty_state = ttk.Frame(app.plots_frame, style="Panel.TFrame", padding=18)
    ttk.Label(app.empty_state, text="Nenhum áudio aberto", style="Section.TLabel").pack()
    ttk.Label(app.empty_state, text="Abra um áudio ou retome um projeto salvo.",
              style="PanelMuted.TLabel").pack(pady=(5, 12))
    ttk.Button(app.empty_state, text="Abrir áudio", style="Accent.TButton",
               command=app.open_button.invoke).pack()
    app.empty_state.place(relx=.5, rely=.5, anchor="center")

    def labeled_widgets(parent):
        for child in parent.winfo_children():
            if isinstance(child, (ttk.Label, ttk.Button, ttk.Checkbutton)):
                label = child.cget("text")
                if label and not ("textvariable" in child.keys() and child.cget("textvariable")):
                    yield child, label
            yield from labeled_widgets(child)

    labels = tuple(labeled_widgets(shell))

    def sync_layer(*_):
        layer_choice.set(app.translate(app.layer.get()))

    def sync_messages(*_):
        shown_filename.set(app.translate(app.filename.get()))
        shown_status.set(app.translate(app.status.get()))

    def refresh_language(*_):
        for widget, label in labels:
            widget.configure(text=app.translate(label))
        for tab, label in tabs:
            app.inspector.tab(tab, text=app.translate(label))
        app.layer_box.configure(values=tuple(map(app.translate, layer_keys)))
        if app.info:
            for widget, channel in zip(app.plot_labels, app.info.channel_names):
                widget.configure(text=app._plot_label_text(channel))
        sync_layer()
        sync_messages()

    app.layer.trace_add("write", sync_layer)
    app.filename.trace_add("write", sync_messages)
    app.status.trace_add("write", sync_messages)
    app.language.trace_add("write", refresh_language)
    refresh_language()

    for key, button in (("<Control-o>", app.open_button), ("<Control-s>", app.save_project_button)):
        window.bind(key, lambda _event, target=button: (target.invoke(), "break")[1])
