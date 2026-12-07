"""Windows desktop interface for open-audio-restore."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import wave
import winsound

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "audio.py"
WIDTH, HEIGHT = 512, 256


class Studio:
    def __init__(self, window, workspace):
        self.window = window
        self.workspace = workspace
        self.source = None
        self.cleaned = None
        self.duration = 0
        self.job = None
        self.log = None
        self.plots = []
        self.images = []
        self.anchor = None

        window.title("open-audio-restore")
        window.minsize(590, 730)
        window.configure(bg="#101820")
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TFrame", background="#101820")
        style.configure("TLabel", background="#101820", foreground="#d9e7eb")
        style.configure("Title.TLabel", font=("Segoe UI", 19, "bold"), foreground="#f4f9f9")
        style.configure("TButton", padding=(9, 6))
        style.configure("Accent.TButton", background="#8ce1cf", foreground="#102522")
        style.map("Accent.TButton", background=[("active", "#a9ecde"), ("disabled", "#34434a")],
                  foreground=[("disabled", "#bcc8cb")])

        frame = ttk.Frame(window, padding=(24, 14))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="open-audio-restore", style="Title.TLabel").pack(anchor="w")
        self.filename = tk.StringVar(value="Nenhum WAV aberto")
        ttk.Label(frame, textvariable=self.filename, wraplength=530).pack(anchor="w", pady=(3, 10))
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.open_button = ttk.Button(actions, text="Abrir WAV", command=self.choose)
        self.before_button = ttk.Button(actions, text="Ouvir antes", command=lambda: self.play(self.source))
        self.after_button = ttk.Button(actions, text="Ouvir depois", command=lambda: self.play(self.cleaned))
        self.stop_button = ttk.Button(actions, text="Parar", command=self.stop_playback)
        self.save_button = ttk.Button(actions, text="Salvar WAV", command=self.export)
        for button in (self.open_button, self.before_button, self.after_button, self.stop_button, self.save_button):
            button.pack(side="left", padx=(0, 5))

        self.plots_frame = ttk.Frame(frame)
        self.plots_frame.pack(fill="x", pady=(8, 2))
        profile = ttk.Frame(frame)
        profile.pack(fill="x", pady=(4, 0))
        self.start = tk.StringVar(value="0")
        self.end = tk.StringVar()
        for label, variable in (("Início (s)", self.start), ("Fim (s)", self.end)):
            ttk.Label(profile, text=label).pack(side="left", padx=(0, 5))
            entry = ttk.Entry(profile, width=8, textvariable=variable)
            entry.pack(side="left", padx=(0, 12))
        self.process_button = ttk.Button(profile, text="Reduzir ruído", style="Accent.TButton", command=self.process)
        self.process_button.pack(side="left")
        self.status = tk.StringVar(value="Abra um WAV PCM de 16 bits.")
        ttk.Label(frame, textvariable=self.status, wraplength=530).pack(anchor="w", pady=(8, 0))
        self.start.trace_add("write", self.refresh_selection)
        self.end.trace_add("write", self.refresh_selection)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_buttons()

    def refresh_buttons(self):
        idle = self.job is None
        for button, enabled in (
            (self.open_button, idle), (self.before_button, self.source is not None),
            (self.stop_button, self.source is not None), (self.after_button, self.cleaned is not None),
            (self.save_button, self.cleaned is not None),
            (self.process_button, idle and bool(self.plots)),
        ):
            button.state(["!disabled" if enabled else "disabled"])

    def choose(self):
        path = filedialog.askopenfilename(filetypes=[("WAV", "*.wav")])
        if path:
            self.open_wav(Path(path))

    def open_wav(self, path):
        if self.job:
            return
        try:
            with wave.open(str(path), "rb") as audio:
                rate, channels, frames = audio.getframerate(), audio.getnchannels(), audio.getnframes()
                if audio.getsampwidth() != 2 or channels not in (1, 2) or not frames:
                    raise ValueError("Use WAV PCM de 16 bits, mono ou estéreo.")
        except (OSError, EOFError, ValueError, wave.Error) as error:
            messagebox.showerror("Abrir WAV", str(error))
            return
        self.stop_playback()
        for child in self.plots_frame.winfo_children():
            child.destroy()
        self.plots.clear()
        self.images.clear()
        self.source, self.channels, self.duration = path.resolve(), channels, frames / rate
        self.cleaned = None
        self.start.set("0")
        self.end.set("")
        self.filename.set(f"{path.name}  ·  {rate:,} Hz  ·  {self.duration:.2f} s")
        folder = Path(tempfile.mkdtemp(dir=self.workspace))
        self.run_engine("Gerando espectrogramas…", ["spectrum", self.source, folder, "--no-legend"],
                        lambda: self.show_spectrum(folder, rate))

    def show_spectrum(self, folder, rate):
        for name in (("L", "R") if self.channels == 2 else ("mono",)):
            ttk.Label(self.plots_frame, text=f"{name}  ·  Frequência 0–{rate / 2000:g} kHz").pack(anchor="w")
            photo = tk.PhotoImage(file=str(folder / (name + ".png"))).subsample(2, 2)
            self.images.append(photo)
            canvas = tk.Canvas(self.plots_frame, width=WIDTH, height=HEIGHT, highlightthickness=0, bg="#101820")
            canvas.pack(anchor="w")
            canvas.create_image(0, 0, image=photo, anchor="nw")
            canvas.bind("<ButtonPress-1>", self.select_begin)
            canvas.bind("<B1-Motion>", self.select_move)
            canvas.bind("<ButtonRelease-1>", self.select_move)
            self.plots.append(canvas)
        ttk.Label(self.plots_frame, text=f"0 s  →  {self.duration:.3f} s").pack(anchor="w")
        self.status.set("Arraste no espectrograma um trecho com apenas ruído.")

    def select_begin(self, event):
        self.anchor = event.x
        self.select_move(event)

    def select_move(self, event):
        if self.anchor is None:
            return
        left, right = sorted((self.anchor, event.x))
        self.start.set(f"{self.duration * min(WIDTH, max(0, left)) / WIDTH:.6f}")
        self.end.set(f"{self.duration * min(WIDTH, max(0, right)) / WIDTH:.6f}")

    def bounds(self):
        return tuple(float(v.get().replace(",", ".")) for v in (self.start, self.end))

    def refresh_selection(self, *_):
        try:
            start, end = self.bounds()
        except ValueError:
            start = end = 0
        for canvas in self.plots:
            canvas.delete("interval")
            if 0 <= start < end <= self.duration + 1e-6:
                canvas.create_rectangle(start * WIDTH / self.duration, 0, end * WIDTH / self.duration, HEIGHT,
                                        outline="#a4ffe9", width=2, fill="#a4ffe9", stipple="gray12", tags="interval")

    def process(self):
        try:
            start, end = self.bounds()
            end = min(end, self.duration) if abs(end - self.duration) <= 1e-6 else end
            if not 0 <= start < end <= self.duration:
                raise ValueError
        except ValueError:
            self.status.set("Selecione um intervalo de ruído válido.")
            return
        self.stop_playback()
        self.cleaned = None
        output = Path(tempfile.mkdtemp(dir=self.workspace)) / "tratado.wav"

        def completed():
            self.cleaned = output
            self.status.set("Tratamento concluído. Compare Ouvir antes e Ouvir depois.")

        self.run_engine("Reduzindo ruído…", ["denoise", self.source, output, "--profile-start", start,
                        "--profile-end", end], completed)

    def run_engine(self, status, args, completed):
        self.status.set(status)
        self.log = tempfile.TemporaryFile(dir=self.workspace)
        try:
            self.job = subprocess.Popen([sys.executable, str(ENGINE), *map(str, args)],
                                        stdout=self.log, stderr=self.log, creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as error:
            self.log.close()
            self.log = None
            self.status.set(str(error))
            self.refresh_buttons()
            return
        self.refresh_buttons()
        self.window.after(60, self.poll, completed)

    def poll(self, completed):
        code = self.job.poll()
        if code is None:
            self.window.after(60, self.poll, completed)
            return
        self.job = None
        self.log.seek(0)
        details = self.log.read().decode("utf-8", errors="replace").strip()
        self.log.close()
        self.log = None
        if code:
            self.status.set(details[-460:] or "Falha ao processar o WAV.")
        else:
            try:
                completed()
            except (OSError, tk.TclError) as error:
                self.status.set(str(error))
        self.refresh_buttons()

    def play(self, path):
        if path is not None:
            try:
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            except RuntimeError as error:
                self.status.set(f"Falha de reprodução: {error}")

    def stop_playback(self):
        winsound.PlaySound(None, 0)

    def export(self):
        name = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")],
                                             initialfile=f"{self.source.stem}-tratado.wav")
        if name:
            try:
                destination = Path(name)
                if destination.exists() and os.path.samefile(destination, self.source):
                    raise ValueError("Escolha um caminho diferente do WAV original.")
                with self.cleaned.open("rb") as original, destination.open("xb") as target:
                    shutil.copyfileobj(original, target)
                self.status.set(f"Salvo: {destination.name}")
            except (OSError, ValueError) as error:
                messagebox.showerror("Salvar WAV", str(error))

    def close(self):
        if self.job:
            self.status.set("Aguarde o processamento para fechar.")
            return
        self.stop_playback()
        self.window.destroy()


def main():
    with tempfile.TemporaryDirectory(prefix="studio-", dir=ROOT) as workspace:
        window = tk.Tk()
        Studio(window, workspace)
        window.mainloop()


if __name__ == "__main__":
    main()

