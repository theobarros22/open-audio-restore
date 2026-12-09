"""Drive the released Studio in a disposable Windows runner."""
import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import time

from tests.test_video_export import VideoExportTests

user = c.windll.user32
user.SetProcessDPIAware()
callback = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
root = Path(os.environ["OAR_CLEAN_ROOT"])


def windows(parent=None):
    handles = []
    collect = callback(lambda h, _: handles.append(h) or True)
    if parent:
        user.EnumChildWindows(parent, collect, 0)
    else:
        user.EnumWindows(collect, 0)
    return handles


def title(handle):
    buf = c.create_unicode_buffer(512)
    user.GetWindowTextW(handle, buf, len(buf))
    return buf.value


def rect(handle):
    r = w.RECT()
    user.GetWindowRect(handle, c.byref(r))
    return r


def wait(find, description, seconds=25):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = find()
        if result:
            return result
        time.sleep(.2)
    raise RuntimeError(f"Timed out: {description}; windows: {[title(h) for h in windows() if title(h)]}")


def click(x, y):
    user.SetCursorPos(x, y)
    user.mouse_event(2, 0, 0, 0, 0)
    user.mouse_event(4, 0, 0, 0, 0)


def choose(caption, path):
    hwnd = wait(lambda: next((h for h in windows() if caption in title(h)), None), caption)
    def find_edit():
        candidates = []
        for child in windows(hwnd):
            cls = c.create_unicode_buffer(64)
            user.GetClassNameW(child, cls, len(cls))
            bounds = rect(child)
            if cls.value == "Edit" and user.IsWindowVisible(child) and bounds.right - bounds.left > 50:
                candidates.append(child)
        return max(candidates, key=lambda h: rect(h).top, default=None)

    edit = wait(find_edit, f"filename field in {caption}")
    user.SetForegroundWindow(hwnd)
    bounds = rect(edit)
    click((bounds.left + bounds.right) // 2, (bounds.top + bounds.bottom) // 2)
    env = {**os.environ, "OAR_SYNTHETIC_PATH": str(path)}
    subprocess.run(["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $env:OAR_SYNTHETIC_PATH"],
                   env=env, check=True)
    for key in (0x41, 0x56):
        user.keybd_event(0x11, 0, 0, 0)
        user.keybd_event(key, 0, 0, 0)
        user.keybd_event(key, 0, 2, 0)
        user.keybd_event(0x11, 0, 2, 0)
    time.sleep(.3)
    button = rect(user.GetDlgItem(hwnd, 1))
    click((button.left + button.right) // 2, (button.top + button.bottom) // 2)
    wait(lambda: not user.IsWindow(hwnd), f"close {caption}")


case = VideoExportTests()
case.setUpClass()
process = None
try:
    case.setUp()
    output = root / "verified.mp4"
    process = subprocess.Popen([str(root / "installed" / "OpenAudioRestore.exe")])
    handle = wait(lambda: next((h for h in windows() if title(h) == "Open Audio Restore"), None), "Studio")
    user.ShowWindow(handle, 9)
    user.SetForegroundWindow(handle)
    r = rect(handle)
    print(f"Installed window {r.right-r.left} x {r.bottom-r.top}", flush=True)
    for attempt in range(12):
        if any("Escolher vídeo MP4" in title(h) for h in windows()):
            break
        user.SetForegroundWindow(handle)
        click(r.right - 220, r.top + 102 + (0, -7, 7)[attempt % 3])
        time.sleep(.7)
    choose("Escolher vídeo MP4", case.video)
    choose("Escolher WAV final sincronizado", case.wav)
    choose("Exportar MP4", output)
    wait(output.is_file, "verified MP4", seconds=90)
    assert case.video_packets(case.video) == case.video_packets(output)
    report = subprocess.run(["ffmpeg", "-nostdin", "-i", str(output), "-map", "0:a:0",
                             "-af", "ebur128=peak=true", "-f", "null", "-"],
                            check=True, capture_output=True, text=True).stderr
    value = float(report.rsplit("Peak:", 1)[1].split()[0])
    assert value <= -1.0, value
    print(f"Installed Studio published verified synthetic MP4; identical video packets; peak {value} dBTP.")
finally:
    if process:
        process.terminate()
        process.wait()
    case.doCleanups()
