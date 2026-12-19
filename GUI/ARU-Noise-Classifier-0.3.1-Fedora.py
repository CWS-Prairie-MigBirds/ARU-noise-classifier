#!/usr/bin/env python3
"""ARU Noise Classifier -- point-and-click screening of acoustic recordings.

Runs two fitted R models (an ordinal mixed model and a boosted regression tree)
over recordings, flags recordings where the models disagree, supports manual
validation of a stratified random sample with spectrograms, and lets the user
tune the BRT threshold.

Everything runs on this computer. The page is served on 127.0.0.1 only, with a
per-session token, and the page itself is not allowed to contact any other
address (Content-Security-Policy). Recordings are opened read-only, and their
size and modification time are checked before and after every run.

Start:  python3 aru_noise_gui.py           (first run sets itself up)
Flags:  --install-launcher  --uninstall-launcher  --no-browser  --port N  --selftest  --detach  --stop
"""
import os
import sys
import json
import time
import struct
import shutil
import signal
import socket
import hashlib
import logging
import secrets
import threading
import subprocess
import importlib.util
import re
import csv
import io
import math
import random
import platform
import tempfile
import datetime as dt
from pathlib import Path
from collections import deque, OrderedDict, Counter
from urllib.parse import urlparse, parse_qs
from urllib.request import urlopen
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

APP_NAME = "ARU Noise Classifier"
APP_ID = "aru-noise-gui"
VERSION = "0.3.1"
IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"


def _data_dir():
    if IS_WIN:
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif IS_MAC:
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    d = base / APP_ID
    d.mkdir(parents=True, exist_ok=True)
    return d


DATA = _data_dir()
LOG_FILE = DATA / f"{APP_ID}.log"


def _setup_logging():
    from logging.handlers import RotatingFileHandler
    lg = logging.getLogger(APP_ID)
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        fh = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        lg.addHandler(fh)
        if sys.stderr and sys.stderr.isatty():
            lg.addHandler(logging.StreamHandler())
    return lg


log = _setup_logging()


def notify(msg, urgent=False):
    """Desktop notification (Linux) + log. Used before the page exists."""
    log.info("notify: %s", msg)
    if sys.stderr and sys.stderr.isatty():
        print(msg, file=sys.stderr)
    if not IS_WIN and not IS_MAC and shutil.which("notify-send"):
        try:
            subprocess.Popen(["notify-send", "-a", APP_NAME, "-i", "audio-x-generic",
                              *(["-u", "critical"] if urgent else []), APP_NAME, msg])
        except OSError:
            pass


# ---------------------------------------------------------------------------
# First-run setup: private virtual environment (standard library only here)
# ---------------------------------------------------------------------------
REQUIRED = {"numpy": "numpy", "soundfile": "soundfile", "PIL": "pillow", "openpyxl": "openpyxl"}


def _missing_modules():
    return [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]


def _venv_python():
    v = DATA / "venv"
    return v / ("Scripts/python.exe" if IS_WIN else "bin/python3")


def bootstrap(argv):
    if getattr(sys, "frozen", False) or not _missing_modules():
        return
    if os.environ.get("RQC_IN_VENV"):
        notify("Setup failed: Python packages are still missing (" + ", ".join(_missing_modules())
               + f"). See {LOG_FILE}", urgent=True)
        sys.exit(1)
    vpy = _venv_python()
    try:
        if not vpy.exists():
            notify("First-time setup: creating a private Python environment (about 1-2 minutes)...")
            subprocess.run([sys.executable, "-m", "venv", str(DATA / "venv")], check=True,
                           capture_output=True)
        notify("Installing Python packages: " + ", ".join(REQUIRED.values()))
        r = subprocess.run([str(vpy), "-m", "pip", "install", "--disable-pip-version-check", "-q",
                            *REQUIRED.values()], capture_output=True, text=True)
        log.info("pip stdout: %s\npip stderr: %s", r.stdout[-4000:], r.stderr[-4000:])
        if r.returncode != 0:
            notify("Could not install Python packages (is the computer online for this one-time "
                   f"setup?). Details: {LOG_FILE}", urgent=True)
            sys.exit(1)
    except (subprocess.CalledProcessError, OSError) as e:
        notify(f"Setup failed: {e}. On Fedora: sudo dnf install python3", urgent=True)
        sys.exit(1)
    env = dict(os.environ, RQC_IN_VENV="1")
    os.execve(str(vpy), [str(vpy), os.path.abspath(__file__), *argv], env)


# ---------------------------------------------------------------------------
# App-menu launcher (Linux)
# ---------------------------------------------------------------------------
ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="14" fill="#1f6f5c"/>
<g fill="#ffffff"><rect x="10" y="28" width="5" height="12" rx="2.5"/><rect x="19" y="20" width="5" height="28" rx="2.5"/>
<rect x="28" y="14" width="5" height="40" rx="2.5"/><rect x="37" y="22" width="5" height="24" rx="2.5"/></g>
<circle cx="48" cy="44" r="9" fill="#ffffff"/><path d="M44 44l3 3 5-6" stroke="#1f6f5c" stroke-width="3" fill="none"
stroke-linecap="round" stroke-linejoin="round"/></svg>"""


def _launcher_paths():
    share = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (share / "applications" / f"{APP_ID}.desktop",
            share / "icons" / "hicolor" / "scalable" / "apps" / f"{APP_ID}.svg",
            DATA / "app" / "aru_noise_gui.py")


def install_launcher(quiet=False):
    if IS_WIN or IS_MAC or getattr(sys, "frozen", False):
        return
    desktop, icon, app_copy = _launcher_paths()
    for p in (desktop, icon, app_copy):
        p.parent.mkdir(parents=True, exist_ok=True)
    src = Path(os.path.abspath(__file__))
    if src != app_copy:
        shutil.copy2(src, app_copy)
    icon.write_text(ICON_SVG, encoding="utf-8")
    py = shutil.which("python3") or sys.executable
    desktop.write_text(
        "[Desktop Entry]\nType=Application\n"
        f"Name={APP_NAME}\nComment=Screen ARU recordings for noise (runs locally)\n"
        f"Exec={py} {app_copy}\nIcon={APP_ID}\nTerminal=false\n"
        "Categories=Science;Audio;\nKeywords=bioacoustics;ARU;noise;recordings;\n", encoding="utf-8")
    try:
        os.chmod(src, os.stat(src).st_mode | 0o111)
    except OSError:
        pass
    if not quiet:
        print(f"Launcher installed: look for '{APP_NAME}' in your app menu.")


def uninstall_launcher():
    for p in _launcher_paths():
        if p.exists():
            p.unlink()
    print("Launcher removed. Your results and settings were not touched.")


# ---------------------------------------------------------------------------
# Settings, file safety helpers
# ---------------------------------------------------------------------------
SETTINGS_FILE = DATA / "settings.json"
AUDIO_EXTS = [".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff"]
DEFAULT_EXTS = [".wav", ".flac"]


def atomic_write_bytes(path, data):
    """Write via a temp file in the same folder, then rename over the target."""
    path = Path(path)
    try:
        mode = os.stat(path).st_mode & 0o777
    except OSError:
        um = os.umask(0)
        os.umask(um)
        mode = 0o666 & ~um
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)  # only ever our own temp file
        except OSError:
            pass
        raise


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode("utf-8"))


class Settings:
    def __init__(self):
        self.lock = threading.Lock()
        try:
            self.d = json.loads(SETTINGS_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            self.d = {}

    def get(self, k, default=None):
        return self.d.get(k, default)

    def update(self, **kw):
        with self.lock:
            self.d.update(kw)
            atomic_write_text(SETTINGS_FILE, json.dumps(self.d, indent=2))


WIN_SKIP_DIRS = {"System Volume Information", "Recovery", "PerfLogs", "Config.Msi"}


def windows_drives():
    """Drive letters in use (C, D, ...), read without touching the drives themselves."""
    try:
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
    except Exception:
        return ["C"]
    return [chr(65 + i) for i in range(26) if mask >> i & 1 and i >= 2]


def can_write(folder):
    """True if a file can be created in this (output) folder. The probe is a temporary file that
    the operating system removes as soon as it is closed."""
    if not IS_WIN:
        return os.access(folder, os.W_OK)
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def is_within(child, parent):
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except (ValueError, OSError):
        return False


def human_size(n):
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


# ---------------------------------------------------------------------------
# Recording metadata (read-only header parsing)
# ---------------------------------------------------------------------------
WAMD_IDS = {0: "version", 1: "model", 2: "serial", 3: "firmware", 4: "prefix", 5: "timestamp",
            6: "gps_first", 10: "notes", 18: "microphone"}
RE_DT1 = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})[_T\-]?(\d{2})(\d{2})(\d{2})(?!\d)")
RE_DT2 = re.compile(r"((?:19|20)\d{2})-(\d{2})-(\d{2})[ _T](\d{2})[-:_]?(\d{2})[-:_]?(\d{2})")
RE_AM = re.compile(r"Recorded at (\d{2}):(\d{2}):(\d{2}) (\d{2})/(\d{2})/(\d{4}).*?by AudioMoth ([0-9A-Fa-f]{16})")


def _dec(b):
    return b.split(b"\x00", 1)[0].decode("utf-8", "replace").strip()


def _meta_chunk(cid, b, out):
    """Recorder metadata from a RIFF chunk (LIST/INFO, GUANO, Wildlife Acoustics WAMD)."""
    if cid == b"LIST" and b[:4] == b"INFO":
        i = 4
        while i + 8 <= len(b):
            sid, ssz = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
            val = _dec(b[i + 8:i + 8 + ssz])
            if sid == b"ICMT":
                out["comment"] = val
            elif sid == b"IART":
                out["artist"] = val
            i += 8 + ssz + (ssz & 1)
    elif cid == b"guan":
        g = {}
        for line in b.decode("utf-8", "replace").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                g[k.strip()] = v.strip().strip("\x00")
        out["guano"] = g
    elif cid == b"wamd":
        w, i = {}, 0
        while i + 6 <= len(b):
            sid, ssz = struct.unpack("<HI", b[i:i + 6])
            if sid in WAMD_IDS and sid != 0:
                w[WAMD_IDS[sid]] = _dec(b[i + 6:i + 6 + ssz])
            i += 6 + ssz
        out["wamd"] = w


def read_flac_meta(path):
    """Parse FLAC metadata blocks without decoding audio: stream info, Vorbis comments, and RIFF
    chunks kept by `flac --keep-foreign-metadata` (so Song Meter / GUANO details survive conversion)."""
    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"fLaC":
            return None
        for _ in range(1024):
            h = f.read(4)
            if len(h) < 4:
                break
            last, typ, size = h[0] & 0x80, h[0] & 0x7F, int.from_bytes(h[1:4], "big")
            if typ == 0 and size >= 18:  # STREAMINFO
                b = f.read(size)
                sr = (b[10] << 12) | (b[11] << 4) | (b[12] >> 4)
                total = ((b[13] & 0x0F) << 32) | int.from_bytes(b[14:18], "big")
                out.update(sample_rate=sr, channels=((b[12] >> 1) & 7) + 1,
                           bits=(((b[12] & 1) << 4) | (b[13] >> 4)) + 1)
                if sr and total:
                    out["duration_s"] = total / sr
            elif typ == 4 and size <= 1_000_000:  # VORBIS_COMMENT (little-endian lengths)
                b = f.read(size)
                try:
                    i = 4 + struct.unpack_from("<I", b, 0)[0]
                    n, = struct.unpack_from("<I", b, i)
                    i += 4
                    tags = {}
                    for _k in range(min(n, 1000)):
                        ln, = struct.unpack_from("<I", b, i)
                        kv = b[i + 4:i + 4 + ln].decode("utf-8", "replace")
                        i += 4 + ln
                        if "=" in kv:
                            k, v = kv.split("=", 1)
                            tags.setdefault(k.upper(), v)
                except struct.error:
                    tags = {}
                for k, dst in (("COMMENT", "comment"), ("DESCRIPTION", "comment"), ("ARTIST", "artist"),
                               ("DATE", "date_tag")):
                    if tags.get(k) and dst not in out:
                        out[dst] = tags[k]
            elif typ == 2 and size <= 1_000_000:  # APPLICATION
                b = f.read(size)
                if b[:4] == b"riff" and len(b) >= 12:
                    cid, csz = b[4:8], struct.unpack("<I", b[8:12])[0]
                    _meta_chunk(cid, b[12:12 + csz], out)
            else:
                f.seek(size, 1)
            if last:
                break
    return out


def read_riff(path):
    """Parse WAV/RF64 chunk headers without reading the audio data."""
    out = {}
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) < 12 or hdr[:4] not in (b"RIFF", b"RF64") or hdr[8:12] != b"WAVE":
            return None
        fsize = os.fstat(f.fileno()).st_size
        pos, n = 12, 0
        while pos + 8 <= fsize and n < 256:
            f.seek(pos)
            h = f.read(8)
            if len(h) < 8:
                break
            cid, size = h[:4], struct.unpack("<I", h[4:])[0]
            body = pos + 8
            n += 1
            if cid == b"fmt " and size >= 16:
                fmt, ch, sr, _, ba, bits = struct.unpack("<HHIIHH", f.read(16))
                out.update(channels=ch, sample_rate=sr, block_align=ba, bits=bits)
            elif cid == b"data":
                if size == 0xFFFFFFFF or body + size > fsize:
                    size = fsize - body
                out["data_bytes"] = size
            elif cid in (b"LIST", b"guan", b"wamd") and size <= 1_000_000:
                _meta_chunk(cid, f.read(size), out)
            pos = body + size + (size & 1)
    if out.get("data_bytes") and out.get("block_align") and out.get("sample_rate"):
        out["duration_s"] = out["data_bytes"] / out["block_align"] / out["sample_rate"]
    return out


def _parse_iso(s):
    s = s.strip().replace("/", "-")
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})", s)
    if m:
        try:
            return dt.datetime(*map(int, m.groups()))
        except ValueError:
            return None
    return None


def _dt_from_name(stem):
    for rx in (RE_DT1, RE_DT2):
        m = rx.search(stem)
        if m:
            try:
                return dt.datetime(*map(int, m.groups())), stem[:m.start()].strip("_- ")
            except ValueError:
                continue
    return None, ""


def extract_metadata(path, root):
    """Everything here is best-effort; missing values stay empty."""
    p = Path(path)
    rel = p.relative_to(root)
    parts = list(rel.parent.parts)
    m = {"file": str(p), "file_name": p.name, "folder": str(rel.parent) if parts else ".",
         "_top": parts, "aru_make": "", "aru_model": "", "aru_serial": "", "recorder_name": "",
         "datetime": "", "date": "", "year": "", "month": "", "hour": "", "latitude": "", "longitude": "",
         "duration_s": "", "sample_rate": "", "channels": "", "meta_source": ""}
    src, when = [], None
    try:
        st = p.stat()
        m["_size"], m["_mtime_ns"] = st.st_size, st.st_mtime_ns
    except OSError:
        m["_size"], m["_mtime_ns"] = -1, -1
    info = None
    try:
        if p.suffix.lower() == ".wav":
            info = read_riff(p)
        elif p.suffix.lower() == ".flac":
            info = read_flac_meta(p)
    except (OSError, struct.error):
        info = None
    if info:
        for k in ("duration_s", "sample_rate", "channels"):
            if info.get(k) is not None:
                m[k] = round(info[k], 3) if k == "duration_s" else info[k]
        w = info.get("wamd") or {}
        if w:
            src.append("WAMD")
            m["aru_make"] = "Wildlife Acoustics"
            m["aru_model"] = w.get("model", "")
            m["aru_serial"] = w.get("serial", "")
            m["recorder_name"] = w.get("prefix", "")
            when = _parse_iso(w.get("timestamp", "")) or when
            gps = w.get("gps_first", "")
            nums = re.findall(r"-?\d+\.\d+", gps)
            if len(nums) >= 2:
                m["latitude"], m["longitude"] = nums[0], nums[1]
        g = info.get("guano") or {}
        if g:
            src.append("GUANO")
            m["aru_make"] = m["aru_make"] or g.get("Make", "")
            m["aru_model"] = m["aru_model"] or g.get("Model", "")
            m["aru_serial"] = m["aru_serial"] or g.get("Serial", "")
            when = when or _parse_iso(g.get("Timestamp", ""))
            pos = g.get("Loc Position", "").split()
            if len(pos) >= 2 and not m["latitude"]:
                m["latitude"], m["longitude"] = pos[0], pos[1]
        if info.get("date_tag") and not when:
            when = _parse_iso(info["date_tag"])
            if when:
                src.append("FLAC tags")
        cm = info.get("comment", "") + " " + info.get("artist", "")
        am = RE_AM.search(cm)
        if am:
            src.append("AudioMoth comment")
            hh, mi, ss, dd, mo, yy, dev = am.groups()
            m["aru_make"], m["aru_model"], m["aru_serial"] = "Open Acoustic Devices", "AudioMoth", dev.upper()
            try:
                when = when or dt.datetime(int(yy), int(mo), int(dd), int(hh), int(mi), int(ss))
            except ValueError:
                pass
    else:
        try:
            si = sf.info(str(p))
            m["duration_s"], m["sample_rate"], m["channels"] = round(si.duration, 3), si.samplerate, si.channels
        except Exception:
            pass
    fn_when, prefix = _dt_from_name(p.stem)
    if fn_when:
        src.append("file name")
        when = when or fn_when
    if prefix and not m["recorder_name"]:
        m["recorder_name"] = prefix
    if when:
        m["datetime"] = when.strftime("%Y-%m-%d %H:%M:%S")
        m["date"] = when.strftime("%Y-%m-%d")
        m["year"], m["month"], m["hour"] = str(when.year), f"{when.month:02d}", f"{when.hour:02d}"
    m["meta_source"] = ", ".join(src)
    return m


# Fields offered for stratification: key -> (label, explanation)
BASE_FIELDS = OrderedDict([
    ("aru_model", "ARU model"), ("aru_serial", "ARU serial number"), ("recorder_name", "Recorder name / file prefix"),
    ("date", "Date"), ("month", "Month"), ("hour", "Hour of day"), ("year", "Year"),
])
MAX_LEVELS = 6


def folder_value(rec, key):
    parts = rec.get("_top", [])
    kind, i = key.split("_")
    i = int(i)
    if kind == "top":
        return parts[i - 1] if len(parts) >= i else ""
    return parts[-i] if len(parts) >= i else ""


def field_value(rec, key):
    if key.startswith("top_") or key.startswith("up_"):
        return folder_value(rec, key)
    return str(rec.get(key, "") or "")


# ---------------------------------------------------------------------------
# Spectrograms (computed on the fly, read-only, cached outside the recordings)
# ---------------------------------------------------------------------------
CACHE = DATA / "cache" / "spectrograms"
AUDIO_CACHE = DATA / "cache" / "audio"
SPEC_STYLE = "viridis-1"  # part of the cache key, so a new colour scheme is never mixed with old images
# viridis colour map (256 RGB triples): quiet = dark blue/purple, loud = yellow; readable with colour-vision deficiency
VIRIDIS = bytes.fromhex(
    "44015444025645045745055946075a46085c460a5d460b5e470d60470e6147106347116447136548146748166848176948186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878482979472a7a472c7a472d7b472e7c472f7d46307e46327e46337f463480453581453781453882443983443a83443b84433d84433e85423f854240864241864142874144874045884046883f47883f48893e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b3b528b3a538b3a548c39558c39568c38588c38598c375a8c375b8d365c8d365d8d355e8d355f8d34608d34618d33628d33638d32648e32658e31668e31678e31688e30698e306a8e2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e26828e26828e25838e25848e25858e24868e24878e23888e23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d"
    "21918c20928c20928c20938c1f948c1f958b1f968b1f978b1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f881fa0881fa1881fa1871fa28720a38620a48621a58521a68522a78522a88423a98324aa8325ab8225ac8226ad8127ad8128ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b32b67a34b67935b77937b87838b9773aba763bbb753dbc743fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c4ec36b50c46a52c56954c56856c66758c7655ac8645cc8635ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece5870cf5773d05675d05477d1537ad1517cd2507fd34e81d34d84d44b86d54989d5488bd6468ed64590d74393d74195d84098d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21ad8e219dae319dde318dfe318e2e418e5e419e7e419eae51aece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725")


def render_spectrogram(path, width=900, height=220, fmax=None, mode="fixed", lo=-100.0, hi=-20.0, channel=0):
    info = sf.info(path)
    sr, total = info.samplerate, info.frames
    nfft = 512 if sr <= 24000 else (1024 if sr <= 96000 else 2048)
    hop = nfft // 2
    nyq = sr / 2
    fmax = nyq if not fmax else min(float(fmax), nyq)
    nframes = max(1, (total - nfft) // hop + 1)
    pool = max(1, math.ceil(nframes / width))
    win = np.hanning(nfft).astype(np.float32)
    scale = np.float32(2.0 / (win.sum() ** 2))
    nb = int(np.floor(fmax / sr * nfft)) + 1
    cols, carry = [], None
    with sf.SoundFile(path) as snd:
        ch = min(channel, snd.channels - 1)
        left = np.zeros(0, np.float32)
        while True:
            blk = snd.read(hop * 512, dtype="float32", always_2d=True)
            if blk.size == 0:
                break
            buf = np.concatenate([left, blk[:, ch]])
            nf = (len(buf) - nfft) // hop + 1
            if nf <= 0:
                left = buf
                continue
            idx = np.arange(nfft)[None, :] + hop * np.arange(nf)[:, None]
            P = (np.abs(np.fft.rfft(buf[idx] * win, axis=1)[:, :nb]) ** 2) * scale
            left = buf[nf * hop:]
            if carry is not None:
                P = np.concatenate([carry, P])
            k = (len(P) // pool) * pool
            if k:
                cols.append(P[:k].reshape(-1, pool, nb).mean(axis=1))
            carry = P[k:] if k < len(P) else None
    if carry is not None and len(carry):
        cols.append(carry.mean(axis=0, keepdims=True))
    if not cols:
        S = np.full((1, nb), 1e-12, np.float32)
    else:
        S = np.concatenate(cols)
    D = 10 * np.log10(S + 1e-20)
    if mode == "auto":
        lo = float(np.percentile(D, 5))
        hi = max(float(np.percentile(D, 99.9)), lo + 30)
    z = np.clip((D - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.15  # >1 keeps quiet background dark
    img = (255 * z).astype(np.uint8).T[::-1]  # rows = frequency, low at bottom; 255 = loudest
    im = Image.fromarray(img, "L").resize((width, height), Image.BILINEAR)
    im = Image.frombytes("P", im.size, im.tobytes())
    im.putpalette(VIRIDIS)
    bio = io.BytesIO()
    im.save(bio, "PNG")
    return bio.getvalue(), {"duration": total / sr, "sample_rate": sr, "fmax": fmax}


def spectrogram_cached(path, **kw):
    st = os.stat(path)
    key = hashlib.sha1(json.dumps([path, st.st_size, st.st_mtime_ns, SPEC_STYLE, sorted(kw.items())]).encode()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{key}.png"
    if f.exists():
        return f.read_bytes()
    png, _ = render_spectrogram(path, **kw)
    atomic_write_bytes(f, png)
    files = sorted(CACHE.glob("*.png"), key=lambda p: p.stat().st_mtime)
    for old in files[:-800]:  # keep the cache bounded (our own cache files only)
        try:
            old.unlink()
        except OSError:
            pass
    return png


def playable_audio(path, force=False):
    """Path of a version of the recording that all browsers play: the original if it is a
    16-bit PCM WAV with 1-2 channels, else a 16-bit copy in the app's own cache folder.
    The original is only read."""
    try:
        info = sf.info(path)
        if not force and info.format == "WAV" and info.subtype == "PCM_16" and info.channels <= 2 \
                and info.samplerate <= 96000:
            return path
    except Exception:
        if not force:
            return path
    st = os.stat(path)
    key = hashlib.sha1(json.dumps([path, st.st_size, st.st_mtime_ns, "pcm16"]).encode()).hexdigest()
    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    out = AUDIO_CACHE / f"{key}.wav"
    if out.exists():
        return str(out)
    tmp = AUDIO_CACHE / f"{key}.{os.getpid()}.{threading.get_ident()}.part"
    with sf.SoundFile(path) as src:  # opened read-only
        nch = min(src.channels, 2)
        with sf.SoundFile(str(tmp), "w", samplerate=src.samplerate, channels=nch, subtype="PCM_16",
                          format="WAV") as dst:
            for blk in src.blocks(blocksize=1 << 18, dtype="int16", always_2d=True):
                dst.write(blk[:, :nch])
    os.replace(tmp, out)
    olds = sorted(AUDIO_CACHE.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    total = 0
    for k, old in enumerate(olds):  # keep the cache small: newest 12 files, at most 400 MB (our own files only)
        try:
            total += old.stat().st_size
            if k >= 12 or (k and total > 400e6):
                old.unlink()
        except OSError:
            pass
    return str(out)


# ---------------------------------------------------------------------------
# Example recordings (Good and Bad) shown to validators; added when the app is built
# ---------------------------------------------------------------------------
EXAMPLES_JSON = '[]'
EXAMPLES = []


def load_examples():
    """Write the built-in examples to the app's cache folder once, so they can be served like files."""
    global EXAMPLES
    text = EXAMPLES_JSON
    if text is None:
        p = Path(__file__).resolve().parent / "examples_bundle.json"
        text = p.read_text("utf-8") if p.exists() else "[]"
    import base64
    out = []
    d = DATA / "cache" / "examples"
    for i, ex in enumerate(json.loads(text)):
        try:
            d.mkdir(parents=True, exist_ok=True)
            a = d / f"example_{i}_{ex['audio_sha'][:12]}{ex['audio_ext']}"
            if not a.exists():
                atomic_write_bytes(a, base64.b64decode(ex["audio"]))
            out.append({"label": ex["label"], "caption": ex.get("caption", ""), "png": ex["png"],
                        "audio_path": str(a), "mime": ex["mime"], "duration": ex["duration"],
                        "fmax": ex["fmax"]})
        except Exception as e:
            log.warning("example %d: %s", i, e)
    EXAMPLES = out


# ---------------------------------------------------------------------------
# Model engine: Python port of 03_covariate_prep.R + the two fitted models
# ---------------------------------------------------------------------------
COVARIATES_SRC = '"""Python port of 03_covariate_prep.R (noise covariates for the recording-quality models).\n\nMirrors, step by step, the R code path used to make the training data:\n  tuneR::readWave(file, from = 0, to = 180, units = "seconds")\n  seewave::meanspec(wav, plot = FALSE)          -> lowfreq_ratio (energy share < 250 Hz)\n  seewave::rms(wav@left)                        -> rms (raw integer sample units!)\n  Ruido::bgNoise(wav, channel, timeBin = 60, dbThreshold = -90)  -> BGN, POW\n  Ruido::ENTspec(wav, channel, timeBin = 60)                      -> ENT\n  summarize_mat() / summarize_channels()        -> *_bird_med, *_bird_max, *_low_med\n\nRuido changed its BGN/POW algorithm between versions, so the variant is a parameter:\n  "1.1"   = Ruido 1.1.0 / 1.1.1  (signal::specgram, histogram via seq()+findInterval, upper bin edge)\n  "1.2.0" = Ruido 1.2.0          (row-wise FD bins, floor() binning, upper bin edge)\n  "1.2.1" = Ruido 1.2.1          (as 1.2.0, but dB relative to the whole recording, bin centre)\nENT, lowfreq_ratio and rms are identical in all three.\n\nOnly reads files. No dependencies beyond numpy.\n"""\nimport math\nimport struct\nimport numpy as np\n\nSTANDARD_LENGTH = 180  # seconds, as in the R script\nVARIANTS = ("1.1", "1.2.0", "1.2.1")\nMODEL_COVARIATES = ["lowfreq_ratio", "rms", "bgn_bird_med", "pow_low_med", "ent_low_med"]\n\n\nclass WaveError(Exception):\n    pass\n\n\n# ---------------------------------------------------------------------------\n# tuneR::readWave(file, from = 0, to = 180, units = "seconds")\n# ---------------------------------------------------------------------------\ndef read_wave_tuner(path, to_seconds=STANDARD_LENGTH):\n    """Return dict(sr, channels, bits, pcm, left, right) with tuneR\'s sample values:\n    8-bit unsigned 0..255, 16/24/32-bit signed integers, IEEE float as stored."""\n    with open(path, "rb") as con:\n        def u32():\n            b = con.read(4)\n            if len(b) < 4:\n                raise WaveError("unexpected end of file")\n            return struct.unpack("<I", b)[0]\n\n        def chars4():\n            return con.read(4).decode("latin-1")\n\n        riff = chars4()\n        flen = u32()\n        wave = chars4()\n        i = 0\n        while not (riff == "RIFF" and wave == "WAVE"):\n            i += 1\n            con.seek(flen - 4, 1)\n            riff, flen, wave = chars4(), u32(), chars4()\n            if i > 5:\n                raise WaveError("This seems not to be a valid RIFF file of type WAVE.")\n        fmt = chars4()\n        i = 0\n        while fmt != "fmt ":\n            i += 1\n            con.seek(u32(), 1)  # tuneR skips chunks without word-alignment padding\n            fmt = chars4()\n            if i > 5:\n                raise WaveError("There seems to be no \'fmt \' chunk in this Wave (?) file.")\n        fmt_len = u32()\n        pcm, channels, sr, bps, block_align, bits = struct.unpack("<HHIIHH", con.read(16))\n        if pcm not in (0, 1, 3, 65534):\n            raise WaveError("Only uncompressed PCM and IEEE_FLOAT Wave formats supported")\n        if bits not in (8, 16, 24, 32, 64):\n            raise WaveError("Only 8-, 16-, 24-, 32- or 64-bit Wave formats supported")\n        subformat = None\n        if fmt_len >= 18:\n            cb = struct.unpack("<H", con.read(2))[0]\n            if cb == 22 and fmt_len == 40:\n                con.read(2 + 4)\n                subformat = struct.unpack("<H", con.read(2))[0]\n                con.read(14)\n            else:\n                con.seek(fmt_len - 18, 1)\n        if subformat is not None and subformat not in (0, 1, 3):\n            raise WaveError("Only uncompressed PCM and IEEE_FLOAT Wave formats supported")\n        data = con.read(4).decode("latin-1")\n        i = 0\n        while data and data != "data":\n            i += 1\n            con.seek(u32(), 1)\n            data = con.read(4).decode("latin-1")\n            if i > 5:\n                raise WaveError("There seems to be no \'data\' chunk in this Wave (?) file.")\n        if not data:\n            raise WaveError("No data chunk found")\n        data_len = u32()\n        nbytes = bits // 8\n        is_float = pcm == 3 or subformat == 3\n        if channels > 2:\n            # tuneR returns a WaveMC object; the R script then fails on wav@stereo\n            raise WaveError("more than 2 channels: the R protocol (readWave -> Wave) cannot process this file")\n        to = round(to_seconds * sr)\n        n = min(data_len / nbytes, to * channels)  # from = 1\n        n = int(n)\n        raw = con.read(n * nbytes)\n    n = len(raw) // nbytes\n    raw = raw[:n * nbytes]\n    if is_float:\n        x = np.frombuffer(raw, dtype="<f4" if nbytes == 4 else "<f8").astype(np.float64)\n    elif bits == 24:\n        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int64)\n        v = b[:, 0] + 256 * b[:, 1] + 65536 * b[:, 2]\n        x = (v - (1 << 24) * (v >= (1 << 23))).astype(np.float64)\n    elif bits == 8:\n        x = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)\n    else:\n        x = np.frombuffer(raw, dtype={16: "<i2", 32: "<i4", 64: "<i8"}[bits]).astype(np.float64)\n    if channels == 2:\n        m = len(x) // 2  # matrix(sample.data, nrow = 2)\n        left, right = x[0:2 * m:2], x[1:2 * m:2]\n    else:\n        left, right = x, None\n    return {"sr": sr, "channels": channels, "bits": bits, "pcm": not is_float, "left": left, "right": right}\n\n\nFLAC_BITS = {"PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}\n\n\ndef read_flac_tuner(path, to_seconds=STANDARD_LENGTH):\n    """FLAC is lossless: decode it to the exact integer samples of the WAV it was made from and return\n    what tuneR::readWave(<that WAV>, from = 0, to = 180, units = "seconds") would give\n    (8-bit as unsigned 0..255, 16/24/32-bit as signed integers)."""\n    import soundfile as sf\n    try:\n        with sf.SoundFile(path) as f:  # opened read-only\n            bits = FLAC_BITS.get(f.subtype)\n            if bits is None:\n                raise WaveError(f"unsupported FLAC sample format {f.subtype}")\n            if f.channels > 2:\n                raise WaveError("more than 2 channels: the R protocol (readWave -> Wave) cannot process this file")\n            sr, channels = f.samplerate, f.channels\n            to = round(to_seconds * sr)\n            x = f.read(frames=min(to, f.frames), dtype="int32", always_2d=True)\n    except sf.LibsndfileError as e:\n        raise WaveError(f"could not decode FLAC: {e}")\n    # libsndfile returns integers left-aligned in 32 bits; shift back to the file\'s bit depth (exact)\n    x = (x.astype(np.int64) >> (32 - bits)).astype(np.float64)\n    if bits == 8:\n        x += 128.0  # 8-bit WAV stores unsigned samples, which FLAC keeps as signed (value - 128)\n    left = x[:, 0].copy()\n    right = x[:, 1].copy() if channels == 2 else None\n    return {"sr": sr, "channels": channels, "bits": bits, "pcm": True, "left": left, "right": right}\n\n\ndef read_recording(path, to_seconds=STANDARD_LENGTH):\n    """WAV (tuneR::readWave port) or FLAC (lossless decode), recognised by the file\'s first bytes."""\n    with open(path, "rb") as f:\n        magic = f.read(4)\n    if magic == b"fLaC":\n        return read_flac_tuner(path, to_seconds)\n    return read_wave_tuner(path, to_seconds)\n\n\n# ---------------------------------------------------------------------------\n# R helpers with identical arithmetic\n# ---------------------------------------------------------------------------\ndef r_seq_len_out(a, b, n):\n    """seq(from = a, to = b, length.out = n) as computed by R\'s seq.default."""\n    if n <= 2:\n        return np.array([a, b][:n], dtype=float)\n    if a == b:\n        return np.full(n, a, dtype=float)\n    by = (b - a) / (n - 1)\n    return np.concatenate([[a], a + np.arange(1, n - 1) * by, [b]])\n\n\ndef r_quantile7(xs_sorted, p):\n    """stats::quantile(type = 7) / matrixStats::rowQuantiles on sorted data."""\n    n = len(xs_sorted)\n    index = 1 + max(n - 1, 0) * p\n    lo = math.floor(index)\n    hi = math.ceil(index)\n    qs = xs_sorted[lo - 1]\n    if index > lo and xs_sorted[hi - 1] != qs:\n        h = index - lo\n        qs = (1 - h) * qs + h * xs_sorted[hi - 1]\n    return qs\n\n\ndef r_signif(x, digits=5):\n    """R\'s signif() (fprec): round to `digits` significant digits, half to even."""\n    x = np.asarray(x, dtype=float)\n    out = x.copy()\n    nz = np.isfinite(x) & (x != 0)\n    ax = np.abs(x[nz])\n    e10 = (digits - 1 - np.floor(np.log10(ax))).astype(int)\n    res = np.empty_like(ax)\n    pos = e10 > 0\n    p = 10.0 ** e10[pos]\n    res[pos] = np.rint(ax[pos] * p) / p\n    p = 10.0 ** (-e10[~pos])\n    res[~pos] = np.rint(ax[~pos] / p) * p\n    out[nz] = np.sign(x[nz]) * res\n    return out\n\n\ndef nclass_fd(x):\n    """grDevices::nclass.FD(x, digits = 5) (R 4.x)."""\n    xs = np.sort(r_signif(x, 5))\n    h = 2 * (r_quantile7(xs, 0.75) - r_quantile7(xs, 0.25))\n    if h == 0:\n        al = 1 / 4\n        while h == 0:\n            al = al / 2\n            if al < 1 / 512:\n                break\n            h = (r_quantile7(xs, 1 - al) - r_quantile7(xs, al)) / (1 - 2 * al)\n    if h == 0:\n        h = 3.5 * math.sqrt(np.var(x, ddof=1))\n    if h > 0:\n        return int(math.ceil((x.max() - x.min()) / h * len(x) ** (1 / 3)))\n    return 1\n\n\ndef rows_fd(x):\n    """Ruido 1.2.x rowsFD(z, digits = 5) for one row."""\n    xd = r_signif(x, 5)\n    xs = np.sort(xd)\n    h = 2 * (r_quantile7(xs, 0.75) - r_quantile7(xs, 0.25))\n    if h == 0:\n        al = 1 / 4\n        while h == 0:\n            al = al / 2\n            if al < 1 / 512:\n                break\n            h = (r_quantile7(xs, 1 - al) - r_quantile7(xs, al)) / (1 - 2 * al)\n    if h == 0:\n        h = 3.5 * np.std(xd, ddof=1)\n    if h < 1:\n        return 1\n    return int(math.ceil((x.max() - x.min()) / h * len(x) ** (1 / 3))) + 1\n\n\ndef r_tabulate_which_max(bins, nbins):\n    """which.max(tabulate(bins, nbins)): 1-based, first maximum; values outside 1..nbins ignored."""\n    b = bins[(bins >= 1) & (bins <= nbins)].astype(np.int64)\n    counts = np.bincount(b, minlength=nbins + 1)[1:nbins + 1]\n    return int(np.argmax(counts)) + 1 if nbins > 0 else 1\n\n\n# ---------------------------------------------------------------------------\n# seewave pieces\n# ---------------------------------------------------------------------------\ndef meanspec_lowfreq_ratio(left, sr, wl=512):\n    """lowfreq_ratio from seewave::meanspec(wav, plot = FALSE) (channel 1, hanning, ovlp 0)."""\n    n = len(left)\n    starts = np.arange(1, n + 1 - wl + 1, wl)  # seq(1, n + 1 - wl, wl)\n    if len(starts) == 0:\n        raise WaveError("recording shorter than one 512-sample window")\n    k = np.arange(wl)\n    W = 0.5 - 0.5 * np.cos(2 * np.pi * k / (wl - 1))  # seewave hanning.w\n    frames = left[(starts - 1)[:, None] + k[None, :]] * W\n    z = np.fft.fft(frames, axis=1)[:, : wl // 2] / wl\n    z = 2 * np.abs(z)\n    if not z.max() > 0:\n        raise WaveError("silent or constant signal: nothing to measure (the R protocol fails on this file too)")\n    z = z / z.max()\n    y = z.mean(axis=0)\n    y = y / y.max()\n    y = np.where(y == 0, 1e-06, y)\n    x = r_seq_len_out(0.0, (sr / 2) - (sr / wl), wl // 2) / 1000\n    freq_hz = x * 1000\n    return float(y[freq_hz < 250].sum() / y.sum())\n\n\ndef r_rms(left):\n    return float(np.sqrt(np.mean(left ** 2)))\n\n\n# ---------------------------------------------------------------------------\n# Ruido pieces\n# ---------------------------------------------------------------------------\ndef sample_bins(n_samples, sr, bin_size=60):\n    """Ruido getSampleBins(): 1-based inclusive (b, e) pairs, keeping bins > 10% of the bin size."""\n    step = sr * bin_size\n    b = np.arange(1, n_samples + 1, step)\n    e = np.minimum(b + step - 1, n_samples)\n    keep = (step * 0.1) < (e - b)\n    return list(zip(b[keep].astype(np.int64), e[keep].astype(np.int64)))\n\n\ndef spect_abs(x, wl=512, overlap=256):\n    """|S| from signal::specgram / Ruido .spect with hamming(wl): rows 1..wl/2, one column per frame."""\n    k = np.arange(wl)\n    W = 0.54 - 0.46 * np.cos(2 * np.pi * k / (wl - 1))\n    if len(x) > wl:\n        offs = np.arange(1, len(x) - wl + 1, wl - overlap)  # seq(1, length(x) - wl, by = step)\n    else:\n        offs = np.array([1])\n        if len(x) < wl:\n            x = np.concatenate([x, np.full(wl - len(x), np.nan)])\n    frames = x[(offs - 1)[:, None] + k[None, :]] * W\n    S = np.fft.fft(frames, axis=1)[:, : wl // 2]\n    return np.abs(S).T\n\n\ndef bgn_pow(x, sr, variant, time_bin=60, db_threshold=-90.0, wl=512, overlap=256, dc_fix=True):\n    """BGN and POW matrices (wl/2 rows x time bins) for one channel."""\n    if variant not in VARIANTS:\n        raise ValueError(f"unknown Ruido variant {variant}")\n    if dc_fix:\n        x = x - np.mean(x)\n    bins = sample_bins(len(x), sr, time_bin)\n    if not bins:\n        raise WaveError(f"too short: no {time_bin}-second time bin of at least 10% length (the R protocol fails too)")\n    specs = [spect_abs(x[b - 1:e], wl, overlap) for b, e in bins]\n    gmax = max(s.max() for s in specs) if variant == "1.2.1" else None\n    nrow = wl // 2\n    BGN = np.empty((nrow, len(specs)))\n    POW = np.empty((nrow, len(specs)))\n    for j, s in enumerate(specs):\n        ref = gmax if variant == "1.2.1" else s.max()\n        with np.errstate(divide="ignore", invalid="ignore"):\n            D = 10 * np.log10(s / ref)\n        if np.isnan(D).any():\n            raise WaveError("silent or constant signal: nothing to measure (the R protocol fails on this file too)")\n        if db_threshold is not None:\n            D[D < db_threshold] = db_threshold\n        for i in range(nrow):\n            z = D[i]\n            zmax, zmin = z.max(), z.min()\n            if variant == "1.1":\n                nb = nclass_fd(z)\n                breaks = r_seq_len_out(zmin, zmax, nb + 1)\n                fi = np.searchsorted(breaks, z, side="right")  # findInterval\n                mb = r_tabulate_which_max(fi, int(fi.max()) if fi.size else 1)\n                modal = zmin + mb * (breaks[1] - breaks[0])\n            else:\n                nb = rows_fd(z)\n                width = (zmax - zmin) / nb\n                if width == 0:\n                    mb = 1\n                else:\n                    mb = r_tabulate_which_max(np.floor((z - zmin) / width) + 1, nb)\n                modal = zmin + ((mb - 0.5) if variant == "1.2.1" else mb) * width\n            BGN[i, j] = modal\n            POW[i, j] = zmax - modal\n    return BGN, POW\n\n\ndef ent(x, sr, time_bin=60, wl=512, overlap=256):\n    """Ruido ENTspec: 1 - normalised temporal entropy of |S|^2, per frequency row and time bin."""\n    out = []\n    for b, e in sample_bins(len(x), sr, time_bin):\n        a2 = spect_abs(x[b - 1:e], wl, overlap) ** 2\n        tot = a2.sum(axis=1)\n        tot[tot == 0] = 1\n        pmf = a2 / tot[:, None]\n        with np.errstate(divide="ignore", invalid="ignore"):\n            term = np.where(pmf > 0, pmf * np.log2(pmf), 0.0)\n        H = -term.sum(axis=1) / math.log2(a2.shape[1])\n        out.append(1 - H)\n    return np.column_stack(out)\n\n\n# ---------------------------------------------------------------------------\n# 03_covariate_prep.R summaries\n# ---------------------------------------------------------------------------\ndef summarize_mat(m, sr, prefix, bird_hz=(1000, 12000), low_hz=1000):\n    m = np.array(m, dtype=float)\n    m[~np.isfinite(m)] = np.nan\n    nrow = m.shape[0]\n    freqs = ((np.arange(1, nrow + 1) - 0.5) * (sr / 2)) / nrow\n    bird = (freqs >= bird_hz[0]) & (freqs <= bird_hz[1])\n    low = freqs < low_hz\n    per_min = np.nanmedian(m[bird, :], axis=0)\n    return {f"{prefix}_bird_med": float(np.nanmedian(per_min)),\n            f"{prefix}_bird_max": float(np.nanmax(per_min)),\n            f"{prefix}_low_med": float(np.nanmedian(m[low, :]))}\n\n\ndef summarize_channels(mats, sr, prefix):\n    """mats: {"left": matrix, "right": matrix} (or just left). Returns averaged + per-channel values."""\n    per = {ch: summarize_mat(m, sr, prefix) for ch, m in mats.items()}\n    keys = list(next(iter(per.values())))\n    out = {k: float(np.mean([per[ch][k] for ch in per])) for k in keys}\n    for ch, vals in per.items():\n        for k, v in vals.items():\n            out[k.replace(prefix, f"{prefix}_{ch[0]}", 1)] = v\n    return out\n\n\ndef compute_covariates(path, variant="1.1"):\n    """All covariates of get_noise_metrics() for one file, plus recording properties."""\n    w = read_recording(path, STANDARD_LENGTH)\n    sr, left, right = w["sr"], w["left"], w["right"]\n    if len(left) < 1024:\n        raise WaveError("recording too short")\n    chans = {"left": left} if right is None else {"left": left, "right": right}\n    out = {"lowfreq_ratio": meanspec_lowfreq_ratio(left, sr), "rms": r_rms(left)}\n    bp = {ch: bgn_pow(x, sr, variant) for ch, x in chans.items()}\n    out.update(summarize_channels({ch: v[0] for ch, v in bp.items()}, sr, "bgn"))\n    out.update(summarize_channels({ch: v[1] for ch, v in bp.items()}, sr, "pow"))\n    out.update(summarize_channels({ch: ent(x, sr) for ch, x in chans.items()}, sr, "ent"))\n    out["_sr"], out["_bits"], out["_channels"] = sr, w["bits"], w["channels"]\n    out["_seconds_used"] = len(left) / sr\n    out["_pcm"] = w["pcm"]\n    return out\n\n\nif __name__ == "__main__":  # quick CLI: python3 covariates.py <variant> files...\n    import sys, csv\n    variant = sys.argv[1]\n    wr = None\n    for f in sys.argv[2:]:\n        try:\n            r = {"file": f, **compute_covariates(f, variant), "error": ""}\n        except Exception as e:\n            r = {"file": f, "error": str(e)}\n        if wr is None:\n            wr = csv.DictWriter(sys.stdout, fieldnames=list(r), extrasaction="ignore")\n            wr.writeheader()\n        wr.writerow(r)\n\n\n# ---------------------------------------------------------------------------\n# Deterministic self-test recordings (integer arithmetic only -> identical on\n# every computer). Expected covariates were computed with R (tuneR, seewave,\n# Ruido 1.1.0 / 1.2.0 / 1.2.1) and are stored in the app.\n# ---------------------------------------------------------------------------\ndef selftest_wav_bytes(kind):\n    sr, secs, ch = ((24000, 70, 1), (16000, 65, 2))[kind]\n    n = sr * secs\n    k = np.arange(n, dtype=np.uint64)\n    h = ((k * np.uint64(2654435761) + np.uint64(12345 + 977 * kind)) & np.uint64(0xFFFFFFFF)) >> np.uint64(16)\n    noise = (h.astype(np.int64) - 32768) // 64                       # broadband hiss\n    walk = np.cumsum((h.astype(np.int64) % 7) - 3)                   # low-frequency rumble\n    walk = walk - (np.cumsum(walk) // np.maximum(1, np.arange(1, n + 1)))\n    rumble = np.clip(walk * (8 + 20 * kind), -9000, 9000)\n    step = (np.int64(3500 + 1500 * kind) << 32) // sr                # integer phase accumulator\n    phase = (np.arange(n, dtype=np.int64) * step) & 0xFFFFFFFF\n    tri = np.abs((phase >> 16) - 32768) - 16384\n    gate = ((k.astype(np.int64) // (sr // 4)) % 9 == 0)               # short "calls"\n    x = np.clip(noise + rumble + (tri // 2) * gate, -32768, 32767).astype("<i2")\n    if ch == 2:\n        x = np.stack([x, (x.astype(np.int64) * 3 // 4).astype("<i2")], 1).reshape(-1)\n    pcm = x.tobytes()\n    fmt = struct.pack("<HHIIHH", 1, ch, sr, sr * 2 * ch, 2 * ch, 16)\n    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm\n    return b"RIFF" + struct.pack("<I", len(body)) + body\n'
MODELS_SRC = '"""Evaluate the two fitted models from aru_noise_models.json (written by export_model_bundle.R).\n\nOrdinal (ordinal::clmm2, logistic link, flexible thresholds with nominal effects):\n  z    = (x - training mean) / training SD                (caret::preProcess center + scale)\n  eta  = sum(beta_k * location term_k(z))                  e.g. rms, rms:lowfreq_ratio\n  th_j = sum(Theta[t, j] * nominal term_t(z))              (Intercept), lowfreq_ratio, ...\n  P(Y <= j) = plogis(th_j - eta);  site random effect = 0, as predict() does for new sites\nBRT (gbm, bernoulli): f = initF + sum of tree leaf values (shrinkage included); P(Good) = plogis(f)\n"""\nimport json\nimport math\nimport numpy as np\n\n\ndef _term_value(term, row):\n    if term == "(Intercept)":\n        return 1.0\n    v = 1.0\n    for part in term.split(":"):\n        v *= row[part]\n    return v\n\n\ndef plogis(x):\n    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))\n\n\nclass Models:\n    def __init__(self, bundle):\n        self.b = bundle\n        o = bundle["ordinal"]\n        if o["link"] != "logistic":\n            raise ValueError("only the logistic link is supported")\n        self.ord_vars = list(o["predictors"])\n        self.mean = {k: float(v) for k, v in o["scale_mean"].items()}\n        self.sd = {k: float(v) for k, v in o["scale_sd"].items()}\n        self.loc_terms, self.beta = o["location_terms"], [float(x) for x in o["beta"]]\n        self.nom_terms = o["nominal_terms"]\n        self.theta = [[float(x) for x in col] for col in o["theta"]]\n        self.levels = o["levels"]\n        self.good_cut, self.bad_cut = float(o["good_cut"]), float(o["bad_cut"])\n        t = bundle["brt"]\n        self.brt_vars = list(t["predictors"])\n        self.init_f = float(t["init_f"])\n        self.trees = [(np.array(tr["v"]), np.array(tr["s"], dtype=float), np.array(tr["l"]),\n                       np.array(tr["r"]), np.array(tr["m"])) for tr in t["trees"]]\n        self.brt_threshold = float(t["optimized_threshold"])\n        self.predictors = list(dict.fromkeys(self.ord_vars + self.brt_vars))\n\n    @classmethod\n    def load(cls, path_or_text):\n        if isinstance(path_or_text, (bytes, str)) and str(path_or_text).lstrip().startswith("{"):\n            return cls(json.loads(path_or_text))\n        with open(path_or_text, encoding="utf-8") as f:\n            return cls(json.load(f))\n\n    # ---- ordinal -------------------------------------------------------------\n    def ordinal_probs(self, x):\n        """x: dict of raw covariates -> (P(Good), P(Borderline), P(Bad))."""\n        z = {k: (float(x[k]) - self.mean[k]) / self.sd[k] for k in self.ord_vars}\n        eta = sum(b * _term_value(t, z) for t, b in zip(self.loc_terms, self.beta))\n        nom = [_term_value(t, z) for t in self.nom_terms]\n        cum = [plogis(sum(th * v for th, v in zip(col, nom)) - eta) for col in self.theta]\n        cum = cum + [1.0]\n        probs = [cum[0]] + [cum[j] - cum[j - 1] for j in range(1, len(cum))]\n        return tuple(probs)\n\n    def ordinal_class(self, probs, good_cut=None, bad_cut=None):\n        """classify_two_threshold() from script 05."""\n        g = self.good_cut if good_cut is None else good_cut\n        b = self.bad_cut if bad_cut is None else bad_cut\n        if probs[2] >= b:\n            return "Bad"\n        if probs[0] >= g:\n            return "Good"\n        return "Borderline"\n\n    # ---- BRT -------------------------------------------------------------------\n    def brt_f(self, x):\n        xv = [float(x[k]) for k in self.brt_vars]\n        f = self.init_f\n        for v, s, l, r, m in self.trees:\n            node = 0\n            while v[node] >= 0:\n                val = xv[v[node]]\n                if math.isnan(val):\n                    node = m[node]\n                elif val < s[node]:\n                    node = l[node]\n                else:\n                    node = r[node]\n            f += s[node]\n        return f\n\n    def brt_prob(self, x):\n        return plogis(self.brt_f(x))\n\n    # ---- check against the R session ----------------------------------------------\n    def selftest(self):\n        ref = self.b["reference"]\n        ro, rb = ref["ordinal"], ref["brt"]\n        n = len(ro["p_good"])\n        d_ord = 0.0\n        for i in range(n):\n            x = {k: ro["x"][k][i] for k in self.ord_vars}\n            p = self.ordinal_probs(x)\n            d_ord = max(d_ord, abs(p[0] - ro["p_good"][i]), abs(p[1] - ro["p_borderline"][i]),\n                        abs(p[2] - ro["p_bad"][i]))\n        nb = len(rb["p_good"])\n        d_brt = 0.0\n        for i in range(nb):\n            x = {k: rb["x"][k][i] for k in self.brt_vars}\n            d_brt = max(d_brt, abs(self.brt_prob(x) - rb["p_good"][i]))\n        return {"n_ordinal": n, "n_brt": nb, "max_diff_ordinal": d_ord, "max_diff_brt": d_brt,\n                "passed": d_ord < 1e-8 and d_brt < 1e-8}\n'
DEFAULT_MODELS_Z = (
    'eNrUvduSXEeWnvkqNFxJNmDY9rM770a6kM1t2+iqrIwGkqgqWJMgBYIlM7Vazz7/t7YvDyBjB4CskQK7ullVRCIzMsK3+/J1+A//'
    '9uKHP97+9PPr7//y67tfXr1/8V18+eLHd69fvX/904vvXsQt1m9D/Db0b0L6Luqf+s1//X//84uXL959//fX735/8+tbfde/fDP/'
    '/Zt8SZf0zX/Qj+Vvt/htHP9R3/rbqx//9dVfX//+4rt/e/Hru5/evH318/7S6RLiJes7/vrDL3zlEi79EvTnH1+9e6238qJetsvg'
    'G/7ljzc//friu7d//Pzzyxe/v37931/9/bX9xP7z7/94+/pf9OdwyZf24t/1Ar/+/dW7N/oQ9kt///Hdm994vS19v/7m+9/evf7t'
    '8i/66d/fv3r706t3P33/8+u3f33/t+/1M6FvetU3v7z+/oc3b/lC1Z9/+uH793979/r3v/36s9bm26Ev/fzrf//Lu9f/7fsf/3j/'
    '/d/+hxav6Is/vNFr/aDXtC/9KWzb9jJE/fef7Qeuf2V/8+Idn+26mvtnnF/krb59v39RH2ut3r+9+Pn131//rDf2pxf/5ddff9Kn'
    '+E/6y9fvfn7z9jV/ePXTC37bm7f/qo/9869/ffP7+zc/vuD3//jqvX6PPe4/fn6lv33144+vf3v/6oefX3/zv75598vv3/xf3/zw'
    '17ff26f45fVP+uNvetO88f1Pr9++/+BP9n++DO947e9uX+O7D15Bb+Ltr7/wMT54D//ro1fQT3/8ih/8SvbTu9c/vfnx/a/v7OPr'
    't+lrH/42vuWj3/fxj3/00qzS7z++0v7/5fWrtywsr6dtPtolt95rHDmFJ6//3bcpXLaeYgsllriN9vFv1IO9xFhbGluuW6/p47fw'
    '3XYJ2+iph9JCy63Fp29K31FS0F/nWnPJo/d/97f5+0/rTeaW4qX1Vrcxql7t6bvsl5x5e9sIocaYn7zJfOm9pRJSTCFvvd+8ya0X'
    'fm7ErYatlHDwLlPa9Pcj9h7z1v79g/31/rW9x3/g+egHvvv4F3384x9tJj2+H16/1xb6U76MEWMaeas9pVpebpc6Qh9ly73F3kp6'
    'GS5xSzH2sunJbDHoW2KI+oS58RxzLy+/DZfQUk9laNFKt5cpPcZSUtcP5y21P1838PqQ/+H/eat/5xz9x5sd9uTPH21mvdYKKd+/'
    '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'
    '1TRaNm8b7JS9JjpStitnGimpSbAnMh9Kml9cKI0jUSJR5KxSrKcK6k+Q62ZfSK2qgpB8/lc10qp0cuFlzSQCa0uLb55qr95SmdK4'
    'Xrm3SxTDyjjH5F+xPnli/atv8wBSFhKf4NBdOS1RXgA6EP+0S4xBbc7uK9XJXZHsw58o3tIeAhvparF8uweD/ScIb7rob1/5nmgY'
    'yJ16l7QEU11jtufQWuLkx8t2ewPWOkwPmC9WyBlCMkmuCV7v4uU0Qg9PCN+VxptZOy/6LYPGM6YdN0h29Xzq0/l8IpKlCMpUFfoB'
    'ak+9h/KFzA2nyKHOlgFD3Ks7MfY94StIZgwC7kqomKURV7StIXlGIFHV5mi72s1/N5UTBdzZrpvU1jtdNAFOONuOpk5zX2CIeiI4'
    'qhI1Zl8nOXkWD39YAYVsb32XjRlINBag6JXpGLMh3jBXtwFFKTtu1dI31f+X//nv/2GqHxLlmULkybytISvKnwiK8s96f2wwmqtF'
    'fpA28iaq2YNhJ4ZlU2YyGyZDT6rlC3ai9z+pMpPGTqUIbrwAtckY+japZngvuRlL/EQjc402sBEvibXnDLaQBedHV1yXkTs5qyd9'
    'C/OY0iswc6NhyP5Y5ZzyhvJLzCK2EB2SFZ0EXFMM9LsGG+sQ6ZBIRM+rL22RLmTI/t9kI+kilnS+SwPPt1Qyz5uHNSmUokKIIeg+'
    '1uZSJtgQMfqcICtoP6jCJX39yDBWTeWLrPMhz/yL29jVqLEP0zdCNl99E82Es3rFPf57IBOVg5C4swAlxM99RNIkSkEnaaIqge8e'
    '+bcDu98Vt99M+Lx6rVcUgkvuJkjS5/luj19PzEBDH6mD0IzMxIirXUbGk9i4coj6/lscyzVqy9xGOTSJj87NvLv4sNPfDMbzRXiN'
    'a9dFdGFQ5O/S+LhgHqK+3xJKE5KCcV9vNtuuMxLB/pIx6c4pAf6SV/ouBfh7M7u+GxWUxcYriRnI27tE4bPbLNGdsyix9qJMzU6R'
    'H93hRInGijlj/xA8+/WeWPD9VO5AkoExE5LvcqfQicmuYzx/R6HicPKvBvBoM2552E7XXoYzwYYwRSl9a3/roKB6KCSWPM7Ug0b0'
    '+5lNot9nWcMqIedZmgTroWEmZ8S7NEke/M/ZQQUAn3VtLg7x5GlbOpH+IT9JfiLsAPqjU0FjSIZ0k0Vk/AOEONC+8+oPv+tY2sFq'
    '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'
    'nH+PkKTm+LVyLTxxhyNd37Mxu+j3eyZzdapnGtczhpmBGmNHvbTLn++J4bwXSu51PcA5+nzbmj9i1k10QVxvYlm7tvMAEN++u9C9'
    'OfFi98YQnTFbaIqrdM+UcUbdr7WbBxRXSVe1eAccX+3OnBSPVqpnDfB4vns+a0ZrQm73zBVv4jxXH37rR3ZvBl62g1Gulu74v++Y'
    'UIyMb67jPr9tVkJ2ZuwqM/rv/1GskL///q9/+e0vv/3519//9bc//+nf//Av/+cPv/81//XXv/z2h3+JVaBBQH1hpPo//I9KZv/w'
    'L1zWGJjXPkMPGvV63eZ6vTYRz0tLPqMcf/jrv/7vehl5x1gkJyBae3/w2RV96wr++Offfv3jX37/t5ZcWd/7y3NTlWFps71xlVtf'
    'HG/HMyygI93a9cW/7FdnFZmpqVvbX8yi7TJHMM6Mff2Xb/4vDi7ri/8vwer1vZcw42wxnEvA5PuDqXfRtKSohmje38tDMKK77jUM'
    '8Z++9r9IzKyvTU/sja22dpJ9ur64WephhNjS8Lr11TpLnDLD8QoC19+tgH9m8rooyu3//OX1xf/P73/6n/W4//6Xv/3z12+k5WAX'
    '2s6EpP/z+yXIF2TZ1quk/B/fHz11I/0EEGvjfr/faJZkM80gz+L7/f+04Hz3b7/+/rf/9e9W2b3Vm3794+9//zX/vl6iPv996U//'
    '/vd6AhUD64W//f5vf/ntX//f/3zxP/7jv/1/bRDRQg=='
)
SELFTEST_EXPECTED = '{"1.1": [{"lowfreq_ratio": 0.145882236899967, "rms": 1669.37949571376, "bgn_bird_med": -29.6171247946974, "bgn_bird_max": -29.6023998376392, "bgn_low_med": -27.4837800837265, "bgn_l_bird_med": -29.6171247946974, "bgn_l_bird_max": -29.6023998376392, "bgn_l_low_med": -27.4837800837265, "pow_bird_med": 8.99248535382849, "pow_bird_max": 9.13200573695932, "pow_low_med": 5.96338709042964, "pow_l_bird_med": 8.99248535382849, "pow_l_bird_max": 9.13200573695932, "pow_l_low_med": 5.96338709042964, "ent_bird_med": 0.14040759844978, "ent_bird_max": 0.156973744736138, "ent_low_med": 0.061680134355351, "ent_l_bird_med": 0.14040759844978, "ent_l_bird_max": 0.156973744736138, "ent_l_low_med": 0.061680134355351}, {"lowfreq_ratio": 0.281941094105896, "rms": 1885.76278119349, "bgn_bird_med": -29.6635517783633, "bgn_bird_max": -29.6635517783633, "bgn_low_med": -24.4546761466283, "bgn_l_bird_med": -29.6976431447244, "bgn_l_bird_max": -29.6976431447244, "bgn_l_low_med": -24.4542226753037, "pow_bird_med": 8.53392059796205, "pow_bird_max": 8.53392059796205, "pow_low_med": 4.51589217028607, "pow_l_bird_med": 8.54722735526024, "pow_l_bird_max": 8.54722735526024, "pow_l_low_med": 4.52741356885325, "ent_bird_med": 0.12769675003351, "ent_bird_max": 0.12769675003351, "ent_low_med": 0.0564056534899417, "ent_l_bird_med": 0.127697342752891, "ent_l_bird_max": 0.127697342752891, "ent_l_low_med": 0.0564052791534292, "bgn_r_bird_med": -29.6294604120023, "bgn_r_bird_max": -29.6294604120023, "bgn_r_low_med": -24.4551296179529, "pow_r_bird_med": 8.52061384066386, "pow_r_bird_max": 8.52061384066386, "pow_r_low_med": 4.50437077171889, "ent_r_bird_med": 0.127696157314129, "ent_r_bird_max": 0.127696157314129, "ent_r_low_med": 0.0564060278264542}], "1.2.0": [{"lowfreq_ratio": 0.145882236899967, "rms": 1669.37949571376, "bgn_bird_med": -29.5986834700372, "bgn_bird_max": -29.4717572664558, "bgn_low_med": -27.6782500255092, "bgn_l_bird_med": -29.5986834700372, "bgn_l_bird_max": -29.4717572664558, "bgn_l_low_med": -27.6782500255092, "pow_bird_med": 8.71372905992811, "pow_bird_max": 8.84359744628665, "pow_low_med": 5.93308345483413, "pow_l_bird_med": 8.71372905992811, "pow_l_bird_max": 8.84359744628665, "pow_l_low_med": 5.93308345483413, "ent_bird_med": 0.140407598449779, "ent_bird_max": 0.156973744736138, "ent_low_med": 0.0616801343553502, "ent_l_bird_med": 0.140407598449779, "ent_l_bird_max": 0.156973744736138, "ent_l_low_med": 0.0616801343553502}, {"lowfreq_ratio": 0.281941094105896, "rms": 1885.76278119349, "bgn_bird_med": -29.7076791612656, "bgn_bird_max": -29.7076791612656, "bgn_low_med": -24.5990213520119, "bgn_l_bird_med": -29.7240183840858, "bgn_l_bird_max": -29.7240183840858, "bgn_l_low_med": -24.6007410809414, "pow_bird_med": 8.51719205172311, "pow_bird_max": 8.51719205172311, "pow_low_med": 4.5331772058069, "pow_l_bird_med": 8.55251546652448, "pow_l_bird_max": 8.55251546652448, "pow_l_low_med": 4.53342963296647, "ent_bird_med": 0.12769675003351, "ent_bird_max": 0.12769675003351, "ent_low_med": 0.0564056534899427, "ent_l_bird_med": 0.12769734275289, "ent_l_bird_max": 0.12769734275289, "ent_l_low_med": 0.0564052791534307, "bgn_r_bird_med": -29.6913399384453, "bgn_r_bird_max": -29.6913399384453, "bgn_r_low_med": -24.5973016230823, "pow_r_bird_med": 8.48186863692173, "pow_r_bird_max": 8.48186863692173, "pow_r_low_med": 4.53292477864733, "ent_r_bird_med": 0.12769615731413, "ent_r_bird_max": 0.12769615731413, "ent_r_low_med": 0.0564060278264546}], "1.2.1": [{"lowfreq_ratio": 0.145882236899967, "rms": 1669.37949571376, "bgn_bird_med": -29.7907307372085, "bgn_bird_max": -29.7472120153266, "bgn_low_med": -27.8674276105974, "bgn_l_bird_med": -29.7907307372085, "bgn_l_bird_max": -29.7472120153266, "bgn_l_low_med": -27.8674276105974, "pow_bird_med": 9.00840288856498, "pow_bird_max": 9.14681641444139, "pow_low_med": 6.11012391424192, "pow_l_bird_med": 9.00840288856498, "pow_l_bird_max": 9.14681641444139, "pow_l_low_med": 6.11012391424192, "ent_bird_med": 0.140407598449779, "ent_bird_max": 0.156973744736138, "ent_low_med": 0.0616801343553502, "ent_l_bird_med": 0.140407598449779, "ent_l_bird_max": 0.156973744736138, "ent_l_low_med": 0.0616801343553502}, {"lowfreq_ratio": 0.281941094105896, "rms": 1885.76278119349, "bgn_bird_med": -29.8690652310525, "bgn_bird_max": -29.8690652310525, "bgn_low_med": -24.7823639948774, "bgn_l_bird_med": -29.8797747390053, "bgn_l_bird_max": -29.8797747390053, "bgn_l_low_med": -24.784169545287, "pow_bird_med": 8.70641985123721, "pow_bird_max": 8.70641985123721, "pow_low_med": 4.69975470018755, "pow_l_bird_med": 8.71955213629362, "pow_l_bird_max": 8.71955213629362, "pow_l_low_med": 4.70000910341613, "ent_bird_med": 0.12769675003351, "ent_bird_max": 0.12769675003351, "ent_low_med": 0.0564056534899427, "ent_l_bird_med": 0.12769734275289, "ent_l_bird_max": 0.12769734275289, "ent_l_low_med": 0.0564052791534307, "bgn_r_bird_med": -29.8583557230997, "bgn_r_bird_max": -29.8583557230997, "bgn_r_low_med": -24.7805584444678, "pow_r_bird_med": 8.6932875661808, "pow_r_bird_max": 8.6932875661808, "pow_r_low_med": 4.69950029695897, "ent_r_bird_med": 0.12769615731413, "ent_r_bird_max": 0.12769615731413, "ent_r_low_med": 0.0564060278264546}]}'
DEFAULT_MODELS_NOTE = 'Built-in models: fitted by re-running the model-fitting sections of 05_ordinal_model_build.R and 06_Recording_Quality_BRT.R, unchanged, on complete_noise_dataset.rds (18 Dec 2026; R 4.3.3, ordinal 2023.12-4, gbm 2.1.8.1, caret 6.0-94, dplyr 1.1.4). The search for ordinal cut-offs gave Good ≥ 0.82 and Bad ≥ 0.55, the values written into script 05, which indicates the same training/test split as your own session. To use the exact model objects from your own R session instead, run export_model_bundle.R and load its file here.\n'
_here = Path(__file__).resolve().parent
if COVARIATES_SRC is None:  # development: read the sibling files
    COVARIATES_SRC = (_here / "covariates.py").read_text("utf-8")
    MODELS_SRC = (_here / "models.py").read_text("utf-8")
    SELFTEST_EXPECTED = (_here / "selftest_expected.json").read_text("utf-8")
    DEFAULT_MODELS_NOTE = (_here / "models_note.txt").read_text("utf-8")
    _dm = _here / "aru_noise_models.json"
    DEFAULT_MODELS_TEXT = _dm.read_text("utf-8") if _dm.exists() else None
else:
    import base64, zlib
    DEFAULT_MODELS_TEXT = zlib.decompress(base64.b64decode(DEFAULT_MODELS_Z)).decode("utf-8")

VARIANT_LABELS = {"1.1": "Ruido 1.1.0 or 1.1.1", "1.2.0": "Ruido 1.2.0", "1.2.1": "Ruido 1.2.1"}
# The training covariates were made with Ruido 1.1.1 (1.1.0 and 1.1.1 behave identically).
RUIDO_VARIANT = "1.1"


def load_source_module(name, src):
    import types
    mod = types.ModuleType(name)
    exec(compile(src, f"<{name}>", "exec"), mod.__dict__)
    sys.modules[name] = mod
    return mod


class ModelSet:
    """The fitted models + covariate protocol, from aru_noise_models.json."""

    def __init__(self, text, source):
        self.text = text
        self.bundle = json.loads(text)
        if self.bundle.get("bundle_format") != 2:
            raise ValueError("This is not a model file written by the current export_model_bundle.R.")
        self.models = MOD.Models(self.bundle)
        self.source = source
        self.fingerprint = hashlib.sha256(text.encode()).hexdigest()[:16]
        cov = self.bundle.get("covariates", {})
        self.ruido_version = cov.get("ruido_version")
        self.variant_from_file = cov.get("ruido_variant")
        self.ranges = self.bundle.get("training_ranges", {})

    def summary(self):
        b, o, t = self.bundle, self.bundle["ordinal"], self.bundle["brt"]
        bp = t.get("best_params") or {}
        bp = {k: (v[0] if isinstance(v, list) and v else v) for k, v in bp.items()}
        return {"source": self.source, "created": b.get("created"), "r_version": b.get("r_version"),
                "packages": b.get("packages", {}), "ord_location": o["location_formula"],
                "ord_nominal": o["nominal_formula"], "good_cut": o["good_cut"], "bad_cut": o["bad_cut"],
                "cut_kappa": o.get("cut_kappa"), "brt_predictors": t["predictors"], "n_trees": t["n_trees"],
                "depth": bp.get("interaction.depth"), "shrinkage": bp.get("shrinkage"),
                "brt_threshold": t["optimized_threshold"], "default_threshold": t.get("default_threshold", 0.5),
                "contam_target": t.get("contamination_target"), "test_auc": t.get("test_auc"),
                "training": b.get("training", {}), "fingerprint": self.fingerprint,
                "ruido_version": self.ruido_version, "variant_from_file": self.variant_from_file,
                "note": DEFAULT_MODELS_NOTE if self.source == "built-in" else ""}


# ---- worker processes (spawned; each loads the code and models once) ----
_W = {}


def _worker_init(cov_src, mod_src, models_text, variant, ranges):
    import numpy  # noqa: F401  (fail early if the environment is broken)
    _W["cov"] = load_source_module("rqc_covariates", cov_src)
    _W["mod"] = load_source_module("rqc_models", mod_src)
    _W["models"] = _W["mod"].Models(json.loads(models_text))
    _W["variant"], _W["ranges"] = variant, ranges


def _worker_score(path):
    t0 = time.time()
    cov, m = _W["cov"], _W["models"]
    try:
        c = cov.compute_covariates(path, _W["variant"])
    except Exception as e:
        return {"file": path, "ok": False, "error": str(e) or type(e).__name__, "seconds": time.time() - t0}
    feats = {k: v for k, v in c.items() if not k.startswith("_")}
    po = m.ordinal_probs(c)
    pb = m.brt_prob(c)
    warn = []
    if not c["_pcm"]:
        warn.append("32/64-bit float audio: rms is on a different scale from the 16-bit training data")
    elif c["_bits"] != 16:
        warn.append(f"{c['_bits']}-bit audio: rms is on a different scale from the 16-bit training data")
    if c["_seconds_used"] < 179.5:
        warn.append(f"only {c['_seconds_used']:.0f} s long (training covariates used the first 180 s)")
    out_of = []
    for k in m.predictors:
        r = _W["ranges"].get(k)
        if r and not (r["min"] <= c[k] <= r["max"]):
            out_of.append(k)
    if out_of:
        warn.append("outside the training range: " + ", ".join(out_of))
    return {"file": path, "ok": True, "features": feats, "ord_p_good": po[0], "ord_p_borderline": po[1],
            "ord_p_bad": po[2], "brt_p_good": pb, "warnings": "; ".join(warn),
            "audio": {"sample_rate": c["_sr"], "bits": c["_bits"], "channels": c["_channels"],
                      "seconds_used": round(c["_seconds_used"], 3)},
            "seconds": time.time() - t0}


def make_pool(workers, models, variant):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context("spawn")
    return ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init,
                               initargs=(COVARIATES_SRC, MODELS_SRC, models.text, variant, models.ranges))


# ---------------------------------------------------------------------------
# Background jobs
# ---------------------------------------------------------------------------
class Job:
    def __init__(self, kind, title):
        self.id = secrets.token_hex(4)
        self.kind, self.title = kind, title
        self.state, self.phase = "running", ""
        self.done = self.total = self.failed = self.warned = 0
        self.started = time.time()
        self.lines = deque(maxlen=300)
        self.result, self.error = None, None
        self.cancel = threading.Event()
        self.procs = []
        self.lock = threading.Lock()

    def say(self, msg):
        with self.lock:
            self.lines.append(time.strftime("%H:%M:%S ") + msg)
        log.info("[%s] %s", self.kind, msg)

    def snapshot(self):
        with self.lock:
            el = time.time() - self.started
            eta = None
            if self.done and self.total and self.state == "running" and self.phase == "models":
                eta = el / self.done * (self.total - self.done)
            return {"id": self.id, "kind": self.kind, "title": self.title, "state": self.state,
                    "phase": self.phase, "done": self.done, "total": self.total, "failed": self.failed, "warned": self.warned,
                    "elapsed": el, "eta": eta, "lines": list(self.lines)[-60:], "result": self.result,
                    "error": self.error}

    def kill(self):
        self.cancel.set()
        for p in self.procs:
            try:
                if IS_WIN:
                    p.terminate()
                else:
                    os.killpg(p.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass


# ---------------------------------------------------------------------------
# A run: one folder of results for one set of recordings
# ---------------------------------------------------------------------------
LABELS = ["Good", "Bad"]
OWN_FILES = {"run_info.json", "recordings.jsonl", "model_outputs.jsonl", "validation_log.csv", "failed_files.csv"}
POOLS = OrderedDict([
    ("disagree", "Models disagree"),
    ("accepted", "Both models say Good"),
    ("bad_both", "Both models say Bad"),
    ("brt_good", "BRT says Good"),
    ("all", "All classified recordings"),
])
META_COLS = {"file", "file_name", "folder", "aru_make", "aru_model", "aru_serial", "recorder_name", "datetime",
             "date", "hour", "latitude", "longitude", "duration_s", "sample_rate", "channels", "metadata_source",
             "status", "error", "warnings", "bit_depth", "seconds_analysed"}
BORDERLINE_RULES = {"not_good": "count as Bad", "good": "count as Good", "review": "flag for review"}


def safe_col(name):
    s = re.sub(r"[^0-9A-Za-z]+", "_", name.strip()).strip("_").lower()
    return s or "field"


class Run:
    def __init__(self, folder):
        self.dir = Path(folder).resolve()
        self.lock = threading.RLock()
        self.info = {}
        self.records = []
        self.index = {}
        self.outputs = {}
        self.labels = {}
        self.dirty = False
        self.last_write_error = None

    # ---- persistence ------------------------------------------------------
    @staticmethod
    def is_run_folder(folder):
        return (Path(folder) / "run_info.json").exists()

    def path(self, name):
        p = (self.dir / name).resolve()
        if p.parent != self.dir:
            raise ValueError("refusing to write outside the run folder")
        if p.suffix.lower() in AUDIO_EXTS:
            raise ValueError("refusing to write an audio-type file")
        return p

    def save_info(self):
        with self.lock:
            atomic_write_text(self.path("run_info.json"), json.dumps(self.info, indent=2, default=str))

    def load(self):
        with self.lock:
            self.info = json.loads(self.path("run_info.json").read_text("utf-8"))
            self.records = []
            rp = self.path("recordings.jsonl")
            if rp.exists():
                for line in rp.read_text("utf-8").splitlines():
                    if line.strip():
                        self.records.append(json.loads(line))
            self.index = {r["file"]: i for i, r in enumerate(self.records)}
            self.outputs = {}
            op = self.path("model_outputs.jsonl")
            if op.exists():
                with open(op, encoding="utf-8") as f:
                    for line in f:
                        try:
                            o = json.loads(line)
                            self.outputs[o["file"]] = o
                        except (ValueError, KeyError):
                            continue  # a half-written last line after a crash
            self.labels = {}
            lp = self.path("validation_log.csv")
            if lp.exists():
                with open(lp, encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        if row.get("label"):
                            self.labels[row["file"]] = row
                        else:
                            self.labels.pop(row["file"], None)
        return self

    def append_output(self, o):
        with self.lock:
            with open(self.path("model_outputs.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(o) + "\n")
            self.outputs[o["file"]] = o

    def add_label(self, file, label, validator, rnd):
        if file not in self.index:
            raise ValueError("unknown recording")
        if label not in LABELS and label != "":
            raise ValueError("unknown label")
        with self.lock:
            lp = self.path("validation_log.csv")
            new = not lp.exists()
            row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "file": file, "label": label,
                   "validator": validator or "", "round": str(rnd if rnd is not None else ""),
                   "previous_label": self.labels.get(file, {}).get("label", "")}
            with open(lp, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            if label:
                self.labels[file] = row
            else:
                self.labels.pop(file, None)
            self.dirty = True

    # ---- classification ---------------------------------------------------
    def rules(self):
        return self.info.get("applied_rules", {})

    def classify(self, rec, rules=None):
        rules = rules or self.rules()
        o = self.outputs.get(rec["file"])
        lab = self.labels.get(rec["file"])
        c = {"status": "", "error": "", "ord_class": "", "brt_class": "", "models_agree": "", "disagreement": "",
             "final_class": "", "class_source": "", "category": "pending"}
        if not o:
            c["status"] = "not run"
            return c
        if not o.get("ok"):
            c.update(status="failed", error=o.get("error", ""), category="failed", class_source="Failed to process")
            return c
        c["status"] = "ok"
        pg, pb = o["ord_p_good"], o["ord_p_bad"]
        oc = "Bad" if pb >= rules["ord_bad_cut"] else ("Good" if pg >= rules["ord_good_cut"] else "Borderline")
        bc = "Good" if o["brt_p_good"] >= rules["brt_threshold"] else "Bad"
        ob = {"Good": "Good", "Bad": "Bad"}.get(oc)
        if oc == "Borderline":
            ob = {"not_good": "Bad", "good": "Good"}.get(rules.get("borderline_rule", "not_good"))
        agree = ob is not None and ob == bc
        c.update(ord_class=oc, brt_class=bc, models_agree="yes" if agree else "no")
        if agree:
            c.update(final_class=ob, class_source="Both models agree",
                     category="agree_good" if ob == "Good" else "agree_bad")
        else:
            c["disagreement"] = ("Ordinal Borderline (flagged for review)" if ob is None
                                 else f"Ordinal says {oc}, BRT says {bc}")
            c.update(final_class="Uncertain", class_source="Models disagree (not validated)", category="disagree")
        c["warnings"] = o.get("warnings", "")
        if lab and lab["label"] in ("Good", "Bad"):
            c.update(final_class=lab["label"],
                     class_source="Manual validation", category=c["category"])
            c["validated"] = True
        return c

    def pool_members(self, pool, rules=None):
        out = []
        for r in self.records:
            if r["file"] in self.labels:
                continue
            c = self.classify(r, rules)
            if c["status"] != "ok":
                continue
            if (pool == "all" or (pool == "disagree" and c["category"] == "disagree")
                    or (pool == "accepted" and c["category"] == "agree_good")
                    or (pool == "bad_both" and c["category"] == "agree_bad")
                    or (pool == "brt_good" and c["brt_class"] == "Good")):
                out.append(r)
        return out

    # ---- export -----------------------------------------------------------
    def feature_keys(self):
        keys = []
        pred = self.info.get("engine", {}).get("predictors", [])
        for k in pred:
            if k not in keys:
                keys.append(k)
        for o in self.outputs.values():
            for k in (o.get("features") or {}):
                if k not in keys:
                    keys.append(k)
        return keys

    def level_columns(self):
        names = self.info.get("level_names", {})
        cols = [] if names.get("up_1", "").strip() else [("up_1", "parent_folder")]
        used = {"parent_folder"} | META_COLS
        for key, nm in names.items():
            c = safe_col(nm)
            while c in used:
                c += "_folder"
            used.add(c)
            if nm.strip():
                cols.append((key, c))
        return cols

    def table(self, rules=None):
        rules = rules or self.rules()
        fk = self.feature_keys()
        lvl = self.level_columns()
        fcols = [("feature_" + k if k in META_COLS else k) for k in fk]
        head = (["file", "file_name", "folder"] + [c for _, c in lvl] +
                ["aru_make", "aru_model", "aru_serial", "recorder_name", "datetime", "date", "hour",
                 "latitude", "longitude", "duration_s", "sample_rate", "channels", "metadata_source",
                 "status", "error", "warnings", "bit_depth", "seconds_analysed"] + fcols +
                ["ord_p_good", "ord_p_borderline", "ord_p_bad", "ord_class", "ord_good_cut", "ord_bad_cut",
                 "brt_p_good", "brt_class", "brt_threshold", "borderline_rule", "models_agree", "disagreement",
                 "manual_label", "manual_validator", "manual_time", "validation_round",
                 "final_class", "class_source", "engine"])
        rows = []
        eng = self.info.get("engine", {}).get("label", "")
        for r in self.records:
            c = self.classify(r, rules)
            o = self.outputs.get(r["file"], {})
            f = o.get("features") or {}
            lab = self.labels.get(r["file"], {})
            row = [r["file"], r["file_name"], r["folder"]] + [folder_value(r, k) for k, _ in lvl]
            row += [r.get(k, "") for k in ("aru_make", "aru_model", "aru_serial", "recorder_name", "datetime",
                                            "date", "hour", "latitude", "longitude", "duration_s",
                                            "sample_rate", "channels", "meta_source")]
            au = o.get("audio") or {}
            row += [c["status"], c["error"], o.get("warnings", ""), au.get("bits", ""), au.get("seconds_used", "")]
            row += [f.get(k, "") for k in fk]
            ok = c["status"] == "ok"
            row += [o.get("ord_p_good", "") if ok else "", o.get("ord_p_borderline", "") if ok else "",
                    o.get("ord_p_bad", "") if ok else "", c["ord_class"], rules["ord_good_cut"], rules["ord_bad_cut"],
                    o.get("brt_p_good", "") if ok else "", c["brt_class"], rules["brt_threshold"],
                    rules.get("borderline_rule", ""), c["models_agree"], c["disagreement"],
                    lab.get("label", ""), lab.get("validator", ""), lab.get("time", ""), lab.get("round", ""),
                    c["final_class"], c["class_source"], eng]
            rows.append(row)
        return head, rows

    def write_results(self, fname=None, rules=None):
        with self.lock:
            fname = fname or self.info["results_file"]
            rules = rules or self.rules()
            head, rows = self.table(rules)
            p = self.path(fname)
            if p.suffix.lower() == ".xlsx":
                atomic_write_bytes(p, self._xlsx(head, rows, rules))
            else:
                bio = io.StringIO()
                w = csv.writer(bio, lineterminator="\n")
                w.writerow(head)
                w.writerows(rows)
                atomic_write_text(p, bio.getvalue())
            self.dirty = False
            self.last_write_error = None
            return str(p)

    def _xlsx(self, head, rows, rules):
        wb = openpyxl.Workbook(write_only=True)
        ws = wb.create_sheet("classifications")
        ws.freeze_panes = "B2"
        ws.append(head)
        for r in rows:
            ws.append([("" if v is None else v) for v in r])
        wi = wb.create_sheet("run info")
        info = [("App", f"{APP_NAME} {VERSION}"), ("Recordings folder", self.info.get("input_folder", "")),
                ("Model engine", self.info.get("engine", {}).get("label", "")),
                ("Models", self.info.get("engine", {}).get("models_source", "")),
                ("Ruido behaviour reproduced", VARIANT_LABELS.get(self.info.get("engine", {}).get("ruido_variant", ""), "")),
                ("Ordinal Good cut-off", rules["ord_good_cut"]), ("Ordinal Bad cut-off", rules["ord_bad_cut"]),
                ("BRT threshold", rules["brt_threshold"]),
                ("Ordinal Borderline is", BORDERLINE_RULES.get(rules.get("borderline_rule"), "")),
                ("Written", dt.datetime.now().isoformat(timespec="seconds"))]
        for k, v in info:
            wi.append([k, v])
        lp = self.path("validation_log.csv")
        if lp.exists():
            wv = wb.create_sheet("validation log")
            with open(lp, encoding="utf-8", newline="") as f:
                for row in csv.reader(f):
                    wv.append(row)
        bio = io.BytesIO()
        wb.save(bio)
        return bio.getvalue()

    def write_failed(self):
        bio = io.StringIO()
        w = csv.writer(bio, lineterminator="\n")
        w.writerow(["file", "error"])
        for o in self.outputs.values():
            if not o.get("ok"):
                w.writerow([o["file"], o.get("error", "")])
        atomic_write_text(self.path("failed_files.csv"), bio.getvalue())


# ---------------------------------------------------------------------------
# Stratified random sampling
# ---------------------------------------------------------------------------
def allocate(sizes, n, how, at_least_one, rng):
    """sizes: {stratum: N_h}. Returns {stratum: n_h}."""
    keys = sorted(sizes)
    total = sum(sizes.values())
    n = max(0, min(int(n), total))
    alloc = {k: 0 for k in keys}
    if n == 0:
        return alloc
    if how == "equal":
        remaining = n
        open_k = [k for k in keys if sizes[k] > 0]
        while remaining > 0 and open_k:
            share = max(1, remaining // len(open_k))
            order = open_k[:]
            rng.shuffle(order)
            for k in order:
                if remaining <= 0:
                    break
                add = min(share, sizes[k] - alloc[k], remaining)
                alloc[k] += add
                remaining -= add
            open_k = [k for k in open_k if alloc[k] < sizes[k]]
        return alloc
    if at_least_one and n >= len(keys):
        for k in keys:
            alloc[k] = 1
    rest = n - sum(alloc.values())
    cap = {k: sizes[k] - alloc[k] for k in keys}
    capt = sum(cap.values())
    if rest > 0 and capt > 0:
        quotas = {k: rest * cap[k] / capt for k in keys}
        for k in keys:
            alloc[k] += int(math.floor(quotas[k]))
        left = n - sum(alloc.values())
        order = sorted(keys, key=lambda k: (-(quotas[k] - math.floor(quotas[k])), rng.random()))
        for k in order:
            if left <= 0:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                left -= 1
    return alloc


def strata_of(records, fields):
    groups = OrderedDict()
    for r in sorted(records, key=lambda r: r["file"]):
        key = " · ".join((field_value(r, f) or ("(top level)" if f[:3] in ("up_", "top") else "(unknown)"))
                         for f in fields) if fields else "All"
        groups.setdefault(key, []).append(r)
    return groups


# ---------------------------------------------------------------------------
# Application state + API
# ---------------------------------------------------------------------------
class App:
    def __init__(self):
        self.settings = Settings()
        self.lock = threading.RLock()
        self.job = None
        self.models = None
        self.models_error = None
        self.selftest = None
        self.scan = None
        self.run = None
        self.last_seen = time.time()
        self._flusher = threading.Thread(target=self._flush_loop, daemon=True)
        self._flusher.start()
        path = self.settings.get("models_file")
        try:
            if path:
                self.models = ModelSet(Path(path).read_text("utf-8"), path)
            elif DEFAULT_MODELS_TEXT:
                self.models = ModelSet(DEFAULT_MODELS_TEXT, "built-in")
        except Exception as e:
            self.models_error = f"Could not load {path or 'the built-in models'}: {e}"
        st = self.settings.get("selftest") or {}
        if self.models and st.get("fingerprint") == self.models.fingerprint and st.get("variant") == self.variant():
            self.selftest = st
        if self.settings.get("last_run") and Run.is_run_folder(self.settings.get("last_run")):
            try:
                self.run = Run(self.settings.get("last_run")).load()
            except Exception as e:
                log.warning("could not reopen last run: %s", e)

    def _flush_loop(self):
        while True:
            time.sleep(2.5)
            run = self.run
            if run and run.dirty:
                try:
                    run.write_results()
                except Exception as e:
                    run.last_write_error = (f"Could not update {run.info.get('results_file')}: {e}. "
                                            "If the file is open in another program, close it; "
                                            "your labels are safe in validation_log.csv.")
                    log.warning(run.last_write_error)

    # ---- status -------------------------------------------------------------
    def variant(self):
        """Ruido behaviour to reproduce: fixed to Ruido 1.1.1, used for the training covariates."""
        return RUIDO_VARIANT if self.models else None

    def engine_state(self):
        problems = []
        if not self.models:
            problems.append(self.models_error or "No model file loaded.")
        return {"ready": not problems, "problems": problems, "variant": self.variant(),
                "variant_label": VARIANT_LABELS.get(self.variant() or "", "")}

    def api_state(self, body):
        return {"version": VERSION, "app": APP_NAME, "models": self.models.summary() if self.models else None,
                "models_error": self.models_error, "engine": self.engine_state(),
                "has_examples": bool(EXAMPLES),
                "job": self.job.snapshot() if self.job else None, "run": self.run_summary(),
                "settings": {k: self.settings.get(k) for k in
                             ("input_folder", "out_parent", "format", "validator", "workers", "spec", "guide_seen")},
                "cpu": os.cpu_count() or 2, "platform": platform.system()}

    def run_summary(self):
        run = self.run
        if not run:
            return None
        cnt = Counter()
        for r in run.records:
            c = run.classify(r)
            cnt[c["category"]] += 1
            if c["category"] == "disagree" and not c.get("validated"):
                cnt["disagree_open"] += 1
            if c.get("warnings"):
                cnt["attention"] += 1
            if r["file"] in run.labels:
                cnt["validated"] += 1
        return {"folder": str(run.dir), "name": run.dir.name, "input_folder": run.info.get("input_folder"),
                "results_file": run.info.get("results_file"), "rules": run.rules(),
                "results_path": str(run.dir / (run.info.get("results_file") or "")),
                "status": run.info.get("status"), "engine": run.info.get("engine", {}),
                "n": len(run.records), "counts": dict(cnt), "rounds": len(run.info.get("rounds", [])),
                "write_error": run.last_write_error, "versions": run.info.get("versions", []),
                "created": run.info.get("created"), "integrity": run.info.get("integrity")}

    def api_ping(self, body):
        return {"ok": True}

    # ---- models tab ------------------------------------------------------------
    def api_load_models(self, body):
        p = Path(body.get("path", "")).expanduser()
        if p.is_dir():
            cands = sorted(p.glob("*.json"))
            p = next((c for c in cands if c.name == "aru_noise_models.json"), cands[0] if cands else p)
        if not p.is_file():
            raise ValueError("Choose the aru_noise_models.json file written by export_model_bundle.R.")
        try:
            self.models = ModelSet(p.read_text("utf-8"), str(p.resolve()))
        except (ValueError, KeyError) as e:
            raise ValueError(f"That file could not be used: {e}")
        self.models_error = None
        self.selftest = None
        self.settings.update(models_file=str(p.resolve()))
        return self.api_state({})

    def api_use_builtin(self, body):
        if not DEFAULT_MODELS_TEXT:
            raise ValueError("This copy of the app has no built-in models.")
        self.models = ModelSet(DEFAULT_MODELS_TEXT, "built-in")
        self.models_error = None
        self.selftest = None
        self.settings.update(models_file=None)
        return self.api_state({})

    def api_selftest(self, body):
        if not self.models:
            raise ValueError("Load a model file first.")
        res = self.models.models.selftest()
        exp = json.loads(SELFTEST_EXPECTED)
        variant = self.variant()
        cov_res = {}
        for v in [variant]:
            worst = 0.0
            for i, ref in enumerate(exp[v]):
                fd, tmp = tempfile.mkstemp(suffix=".wav", dir=str(DATA))
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(COV.selftest_wav_bytes(i))
                    got = COV.compute_covariates(tmp, v)
                finally:
                    os.unlink(tmp)  # our own temporary test file
                for k, x in ref.items():
                    worst = max(worst, abs(got[k] - x) / max(1.0, abs(x)))
            cov_res[v] = worst
        res["covariates_max_rel_diff"] = cov_res
        res["covariates_passed"] = all(d < 1e-8 for d in cov_res.values())
        res["passed"] = bool(res["passed"] and res["covariates_passed"])
        res["time"] = dt.datetime.now().isoformat(timespec="seconds")
        res["fingerprint"], res["variant"] = self.models.fingerprint, variant
        res["numpy"] = np.__version__
        self.selftest = res
        return {"selftest": res}

    # ---- folders --------------------------------------------------------------
    def api_browse(self, body):
        p = body.get("path") or str(Path.home())
        p = Path(p).expanduser()
        if not p.exists():
            p = Path.home()
        if p.is_file():
            p = p.parent
        p = p.resolve()
        dirs, n_audio = [], 0
        show_hidden = bool(body.get("hidden"))
        try:
            with os.scandir(p) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=True):
                            if show_hidden or not e.name.startswith("."):
                                dirs.append({"name": e.name, "path": e.path})
                        elif os.path.splitext(e.name)[1].lower() in AUDIO_EXTS:
                            n_audio += 1
                    except OSError:
                        continue
        except PermissionError:
            raise ValueError(f"No permission to open {p}")
        dirs.sort(key=lambda d: d["name"].lower())
        if IS_WIN:
            dirs = [d for d in dirs if not d["name"].startswith("$") and d["name"] not in WIN_SKIP_DIRS]
        places = [{"name": "Home", "path": str(Path.home())}]
        for cand in [Path.home() / "Desktop", Path.home() / "Documents", Path.home() / "Downloads"]:
            if cand.is_dir():
                places.append({"name": cand.name, "path": str(cand)})
        if IS_WIN:
            od = os.environ.get("OneDrive")
            if od and Path(od).is_dir():
                places.append({"name": "OneDrive", "path": od})
            places += [{"name": f"{d}:", "path": f"{d}:\\", "drive": True} for d in windows_drives()]
        user = os.environ.get("USER", "")
        for base in [Path("/run/media") / user, Path("/media") / user, Path("/media"), Path("/mnt"), Path("/Volumes")]:
            try:
                if base.is_dir():
                    for d in sorted(base.iterdir()):
                        if d.is_dir() and not d.name.startswith("."):
                            places.append({"name": d.name, "path": str(d), "drive": True})
            except OSError:
                pass
        writable = can_write(p) if body.get("purpose") == "output" else os.access(p, os.W_OK)
        return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": dirs[:3000],
                "n_audio": n_audio, "places": places, "writable": writable,
                "is_run": Run.is_run_folder(p), "is_bundle": (p / "aru_noise_models.json").exists(),
                "csv_files": sorted(e.name for e in p.iterdir() if e.is_file() and e.suffix.lower() == ".csv")[:500]
                if body.get("want_csv") else []}

    def api_check_folder(self, body):
        p = Path(body.get("path", "")).expanduser()
        out = {"path": str(p), "exists": p.is_dir()}
        if p.is_dir():
            out["writable"] = can_write(p)
        if body.get("run_name"):
            rd = p / body["run_name"]
            out["target"] = str(rd)
            out["run_exists"] = rd.exists()
            out["run_is_ours"] = Run.is_run_folder(rd)
            out["run_nonempty"] = rd.is_dir() and any(rd.iterdir())
            if self.scan:
                out["inside_input"] = is_within(rd, self.scan["folder"])
        return out

    def api_make_folder(self, body):
        p = Path(body["path"]).expanduser()
        if self.scan and is_within(p, self.scan["folder"]) and not body.get("confirmed_inside"):
            raise ValueError("inside_input")
        p.mkdir(parents=True, exist_ok=True)
        return {"ok": True}

    # ---- scanning & selection --------------------------------------------------
    def api_scan(self, body):
        folder = Path(body["folder"]).expanduser()
        if not folder.is_dir():
            raise ValueError("That recordings folder does not exist.")
        folder = folder.resolve()
        exts = [".wav", ".flac"]  # FLAC is decoded losslessly to the samples readWave would give for the WAV
        rec = bool(body.get("recursive", True))
        files, size, dirs = [], 0, set()
        if rec:
            walker = os.walk(folder)
        else:
            walker = [(str(folder), [], os.listdir(folder))]
        for root, dnames, fnames in walker:
            dnames[:] = sorted(d for d in dnames if not d.startswith("."))
            for fn in sorted(fnames):
                if fn.startswith("."):
                    continue
                if os.path.splitext(fn)[1].lower() in exts:
                    fp = os.path.join(root, fn)
                    try:
                        size += os.path.getsize(fp)
                    except OSError:
                        continue
                    files.append(fp)
                    dirs.add(root)
        self.scan = {"folder": str(folder), "exts": exts, "recursive": rec, "files": files,
                     "selected": set(range(len(files)))}
        self.settings.update(input_folder=str(folder))
        return {"folder": str(folder), "n": len(files), "size": human_size(size), "n_dirs": len(dirs),
                "by_ext": dict(Counter(os.path.splitext(f)[1].lower() for f in files))}

    def api_scan_list(self, body):
        s = self._need_scan()
        flt = (body.get("filter") or "").lower()
        root = s["folder"]
        idx = [i for i, f in enumerate(s["files"]) if not flt or flt in os.path.relpath(f, root).lower()]
        off, lim = int(body.get("offset", 0)), int(body.get("limit", 200))
        items = [{"i": i, "rel": os.path.relpath(s["files"][i], root), "sel": i in s["selected"]}
                 for i in idx[off:off + lim]]
        return {"items": items, "matching": len(idx), "selected": len(s["selected"]), "n": len(s["files"]),
                "matching_selected": sum(1 for i in idx if i in s["selected"])}

    def api_scan_select(self, body):
        s = self._need_scan()
        root = s["folder"]
        if "i" in body:
            i = int(body["i"])
            (s["selected"].add if body.get("value") else s["selected"].discard)(i)
        else:
            flt = (body.get("filter") or "").lower()
            idx = [i for i, f in enumerate(s["files"]) if not flt or flt in os.path.relpath(f, root).lower()]
            if body.get("value"):
                s["selected"].update(idx)
            else:
                s["selected"].difference_update(idx)
        return {"selected": len(s["selected"]), "n": len(s["files"])}

    def _need_scan(self):
        if not self.scan:
            raise ValueError("Scan a recordings folder first.")
        return self.scan

    def _busy(self):
        if self.job and self.job.state == "running":
            raise ValueError("Another task is still running. Wait for it or cancel it.")

    # ---- running the models -----------------------------------------------------
    def api_run_start(self, body):
        self._busy()
        s = self._need_scan()
        eng = self.engine_state()
        if not eng["ready"]:
            raise ValueError("The models are not ready: " + " ".join(eng["problems"]))
        files = [s["files"][i] for i in sorted(s["selected"])] if body.get("only_selected") else list(s["files"])
        if not files:
            raise ValueError("No recordings selected.")
        out_parent = Path(body["out_parent"]).expanduser()
        name = body["run_name"].strip()
        if not name or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError("Please give the run folder a simple name (letters, numbers, - and _).")
        if not out_parent.is_dir():
            raise ValueError("The 'Save in' folder does not exist.")
        rd = (out_parent / name).resolve()
        if is_within(rd, s["folder"]) and not body.get("confirmed_inside"):
            return {"need_confirm": "inside_input"}
        resume = False
        if rd.exists() and any(rd.iterdir()):
            if Run.is_run_folder(rd):
                if not body.get("resume"):
                    return {"need_confirm": "existing_run"}
                resume = True
            else:
                return {"need_confirm": "nonempty"}
        rd.mkdir(parents=True, exist_ok=True)
        fmt = "xlsx" if body.get("format") == "xlsx" else "csv"
        workers = max(1, min(int(body.get("workers") or 1), 16))
        self.settings.update(out_parent=str(out_parent), format=fmt, workers=workers)
        job = Job("run", f"Classifying {len(files):,} recordings")
        self.job = job
        threading.Thread(target=self._run_job, args=(job, rd, files, fmt, workers, resume, eng),
                         daemon=True).start()
        return {"job": job.snapshot()}

    def _engine_info(self, eng):
        m = self.models
        return {"mode": "python", "label": f"Python port of 03_covariate_prep.R ({VARIANT_LABELS[self.variant()]}) "
                                           f"+ fitted models ({'built-in' if m.source == 'built-in' else 'model file'})",
                "models_source": m.source, "models_fingerprint": m.fingerprint,
                "models_created": m.bundle.get("created"), "ruido_variant": self.variant(),
                "selftest_passed": bool(self.selftest and self.selftest.get("passed")),
                "numpy": np.__version__, "python": platform.python_version(),
                "predictors": list(m.models.predictors)}

    def _run_job(self, job, rd, files, fmt, workers, resume, eng):
        try:
            s = self.scan
            if resume:
                run = Run(rd).load()
                if run.info.get("input_folder") != s["folder"]:
                    raise ValueError("That run folder belongs to a different recordings folder.")
                known = set(run.index)
                new = [f for f in files if f not in known]
                job.say(f"Resuming run in {rd.name}: {len(new)} new recordings added to the list.")
            else:
                run = Run(rd)
                mm = self.models.models
                rules = {"ord_good_cut": mm.good_cut, "ord_bad_cut": mm.bad_cut,
                         "brt_threshold": mm.brt_threshold, "borderline_rule": "not_good"}
                prefix = ""
                run.info = {"app": APP_NAME, "app_version": VERSION,
                            "created": dt.datetime.now().isoformat(timespec="seconds"),
                            "input_folder": s["folder"], "extensions": s["exts"], "recursive": s["recursive"],
                            "engine": self._engine_info(eng), "trained_rules": dict(rules), "applied_rules": rules,
                            "results_file": f"{prefix}classifications.{fmt}", "format": fmt,
                            "versions": [{"file": f"{prefix}classifications.{fmt}", "rules": rules,
                                          "created": dt.datetime.now().isoformat(timespec="seconds")}],
                            "rounds": [], "level_names": {}, "status": "running"}
                new = files
            job.phase = "metadata"
            job.total = len(new)
            job.say(f"Reading file headers (date, recorder, duration) for {len(new):,} recordings...")
            recs = []
            root = Path(s["folder"])
            for i, f in enumerate(new):
                if job.cancel.is_set():
                    break
                recs.append(extract_metadata(f, root))
                job.done = i + 1
            with open(run.path("recordings.jsonl"), "a", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            run.records.extend(recs)
            run.index = {r["file"]: i for i, r in enumerate(run.records)}
            run.info["status"] = "running"
            run.save_info()
            self.run = run
            self.settings.update(last_run=str(rd))
            todo = [r["file"] for r in run.records if not run.outputs.get(r["file"], {}).get("ok")]
            todo_set = set(files)
            todo = [f for f in todo if f in todo_set]
            job.phase, job.done, job.total, job.failed = "models", 0, len(todo), 0
            job.started = time.time()
            job.say(f"Running the models on {len(todo):,} recordings with {workers} worker(s)...")
            self._score(job, run, todo, workers)
            # integrity check: recordings must be unchanged
            changed = []
            for r in run.records:
                try:
                    st = os.stat(r["file"])
                    if st.st_size != r.get("_size") or st.st_mtime_ns != r.get("_mtime_ns"):
                        changed.append(r["file"])
                except OSError:
                    changed.append(r["file"])
            run.info["integrity"] = {"checked": dt.datetime.now().isoformat(timespec="seconds"),
                                     "n_checked": len(run.records), "n_changed": len(changed),
                                     "changed_examples": changed[:20]}
            if changed:
                job.say(f"WARNING: {len(changed)} recordings changed on disk during the run "
                        "(not by this app). See run_info.json.")
            else:
                job.say(f"Integrity check: all {len(run.records):,} recordings are unchanged.")
            run.info["status"] = "cancelled" if job.cancel.is_set() else "complete"
            run.save_info()
            run.write_failed()
            path = run.write_results()
            job.say(f"Results saved: {path}")
            job.result = {"results_file": path, "run": self.run_summary()}
            job.state = "cancelled" if job.cancel.is_set() else "done"
        except Exception as e:
            log.exception("run failed")
            job.state, job.error = "error", str(e)

    def _score(self, job, run, todo, workers):
        if not todo:
            return
        workers = max(1, min(workers, len(todo)))
        job.say("Starting worker processes...")
        with make_pool(workers, self.models, self.variant()) as ex:
            pending = {}
            it = iter(todo)
            exhausted = False
            while True:
                while not exhausted and not job.cancel.is_set() and len(pending) < workers * 2:
                    f = next(it, None)
                    if f is None:
                        exhausted = True
                        break
                    pending[ex.submit(_worker_score, f)] = f
                if not pending:
                    break
                done = [fu for fu in list(pending) if fu.done()]
                if not done:
                    time.sleep(0.05)
                    continue
                for fu in done:
                    f = pending.pop(fu)
                    try:
                        o = fu.result()
                    except Exception as e:  # a worker crashed
                        o = {"file": f, "ok": False, "error": f"processing failed: {e}"}
                    run.append_output(o)
                    job.done += 1
                    if not o.get("ok"):
                        job.failed += 1
                        job.say(f"Failed: {os.path.basename(f)}: {o.get('error', '')}")
                    elif o.get("warnings"):
                        job.warned += 1

    def api_cancel(self, body):
        if self.job and self.job.state == "running":
            self.job.say("Cancelling...")
            self.job.kill()
        return {"ok": True}

    def api_job(self, body):
        return {"job": self.job.snapshot() if self.job else None, "run": self.run_summary()}

    # ---- open an existing run ---------------------------------------------------
    def api_open_run(self, body):
        p = Path(body["folder"]).expanduser()
        if not Run.is_run_folder(p):
            raise ValueError("That folder is not a results folder from this app (no run_info.json).")
        self.run = Run(p).load()
        self.settings.update(last_run=str(self.run.dir))
        return {"run": self.run_summary()}

    def _need_run(self):
        if not self.run:
            raise ValueError("No results yet. Classify recordings first, or open a previous run.")
        return self.run

    # ---- results tab --------------------------------------------------------------
    def api_results(self, body):
        run = self._need_run()
        rules = run.rules()
        bins = [{"lo": i / 20, "hi": (i + 1) / 20, "Good": 0, "Borderline": 0, "Bad": 0} for i in range(20)]
        dis = Counter()
        for r in run.records:
            c = run.classify(r, rules)
            if c["status"] != "ok":
                continue
            o = run.outputs[r["file"]]
            b = min(19, int(o["brt_p_good"] * 20))
            bins[b][c["ord_class"]] += 1
            if c["category"] == "disagree":
                dis[c["disagreement"]] += 1
        return {"run": self.run_summary(), "hist": bins, "disagreements": dict(dis)}

    def api_results_table(self, body):
        run = self._need_run()
        cat = body.get("category", "all")
        q = (body.get("search") or "").lower()
        rows = []
        for i, r in enumerate(run.records):
            c = run.classify(r)
            lab = run.labels.get(r["file"], {}).get("label", "")
            if cat == "validated" and not lab:
                continue
            if cat == "attention" and not c.get("warnings"):
                continue
            if cat not in ("all", "validated", "attention") and c["category"] != cat:
                continue
            if q and q not in r["file"].lower():
                continue
            o = run.outputs.get(r["file"], {})
            rows.append({"id": i, "file_name": r["file_name"], "folder": r["folder"], "datetime": r.get("datetime", ""),
                         "ord_class": c["ord_class"], "brt_p": o.get("brt_p_good"), "brt_class": c["brt_class"],
                         "final": c["final_class"], "source": c["class_source"], "label": lab,
                         "error": c["error"], "category": c["category"], "warnings": c.get("warnings", "")})
        off, lim = int(body.get("offset", 0)), int(body.get("limit", 100))
        return {"total": len(rows), "rows": rows[off:off + lim]}

    def item(self, run, i):
        r = run.records[i]
        c = run.classify(r)
        o = run.outputs.get(r["file"], {})
        lab = run.labels.get(r["file"], {})
        return {"id": i, "file": r["file"], "file_name": r["file_name"], "folder": r["folder"],
                "datetime": r.get("datetime", ""), "aru_model": r.get("aru_model", ""),
                "aru_serial": r.get("aru_serial", ""), "duration": r.get("duration_s") or 0,
                "sample_rate": r.get("sample_rate") or 0, "ord_class": c["ord_class"],
                "ord_p": [o.get("ord_p_good"), o.get("ord_p_borderline"), o.get("ord_p_bad")],
                "brt_p": o.get("brt_p_good"), "brt_class": c["brt_class"], "final": c["final_class"],
                "disagreement": c["disagreement"], "label": lab.get("label", ""),
                "validator": lab.get("validator", ""), "category": c["category"],
                "warnings": c.get("warnings", "")}

    def api_item(self, body):
        run = self._need_run()
        return self.item(run, int(body["id"]))

    def api_open_folder(self, body):
        target = body.get("path") or (str(self.run.dir) if self.run else None)
        if not target:
            raise ValueError("Nothing to open.")
        t = Path(target)
        try:
            if IS_WIN:
                os.startfile(str(t if t.is_dir() else t.parent))
            elif IS_MAC:
                subprocess.Popen(["open", "-R", str(t)] if t.is_file() else ["open", str(t)])
            else:
                uri = t.resolve().as_uri()
                meth = "ShowItems" if t.is_file() else "ShowFolders"
                r = subprocess.run(["gdbus", "call", "--session", "--dest", "org.freedesktop.FileManager1",
                                    "--object-path", "/org/freedesktop/FileManager1", "--method",
                                    f"org.freedesktop.FileManager1.{meth}", f"['{uri}']", ""],
                                   capture_output=True, timeout=5) if shutil.which("gdbus") else None
                if not r or r.returncode != 0:
                    for fm in ("nautilus", "nemo", "dolphin", "thunar", "xdg-open"):
                        if shutil.which(fm):
                            subprocess.Popen([fm, str(t if t.is_dir() else t.parent)])
                            break
        except Exception as e:
            raise ValueError(f"Could not open the folder: {e}")
        return {"ok": True}

    # ---- validation -----------------------------------------------------------
    def api_fields(self, body):
        run = self._need_run()
        pool = run.pool_members(body.get("pool", "disagree"))
        names = run.info.get("level_names", {})
        out = []
        maxdepth = max((len(r.get("_top", [])) for r in run.records), default=0)
        upname = {1: "Folder containing the file", 2: "Folder one level up", 3: "Folder two levels up",
                  4: "Folder three levels up", 5: "Folder four levels up", 6: "Folder five levels up"}
        for kind in ("up", "top"):
            for i in range(1, min(MAX_LEVELS, maxdepth) + 1):
                key = f"{kind}_{i}"
                vals = Counter(field_value(r, key) for r in run.records)
                nz = [v for v in vals if v]
                if not nz:
                    continue
                default = upname[i] if kind == "up" else f"Folder level {i} counted from the recordings folder"
                out.append({"key": key, "label": names.get(key) or default, "default_label": default,
                            "custom": bool(names.get(key)), "n_values": len(nz),
                            "n_pool_groups": len(set(field_value(r, key) for r in pool)),
                            "examples": [v for v, _ in vals.most_common(3) if v], "folder": True,
                            "more": kind == "top" or len(nz) < 2})
        for key, lab in BASE_FIELDS.items():
            vals = Counter(field_value(r, key) for r in run.records)
            nz = [v for v in vals if v]
            if not nz:
                continue
            out.append({"key": key, "label": lab, "n_values": len(nz), "examples": [v for v, _ in vals.most_common(3) if v],
                        "n_pool_groups": len(set(field_value(r, key) for r in pool)), "folder": False,
                        "more": len(nz) < 2})
        pools = {k: {"label": v, "n": len(run.pool_members(k))} for k, v in POOLS.items()}
        example = run.records[0]["folder"] if run.records else ""
        return {"fields": out, "pools": pools, "example_folder": example}

    def api_name_level(self, body):
        run = self._need_run()
        with run.lock:
            names = run.info.setdefault("level_names", {})
            nm = (body.get("name") or "").strip()[:40]
            if nm:
                names[body["key"]] = nm
            else:
                names.pop(body["key"], None)
            run.save_info()
            run.dirty = True
        return {"ok": True}

    def _sample_plan(self, body):
        run = self._need_run()
        pool = run.pool_members(body.get("pool", "disagree"))
        fields = [f for f in body.get("fields", []) if isinstance(f, str)][:4]
        groups = strata_of(pool, fields)
        seed = int(body.get("seed") or 0) or random.SystemRandom().randint(1, 999999)
        rng = random.Random(seed)
        alloc = allocate({k: len(v) for k, v in groups.items()}, int(body.get("n") or 0),
                         body.get("allocation", "proportional"), bool(body.get("at_least_one", True)), rng)
        return run, pool, fields, groups, alloc, seed, rng

    def api_sample_preview(self, body):
        run, pool, fields, groups, alloc, seed, rng = self._sample_plan(body)
        rows = [{"stratum": k, "available": len(v), "sample": alloc[k]} for k, v in groups.items()]
        return {"pool_size": len(pool), "n_strata": len(rows), "rows": rows[:400], "total": sum(alloc.values()),
                "seed": seed, "truncated": len(rows) > 400}

    def api_sample_draw(self, body):
        run, pool, fields, groups, alloc, seed, rng = self._sample_plan(body)
        items = []
        for k, recs in groups.items():
            if alloc[k]:
                for r in rng.sample(recs, alloc[k]):
                    items.append({"file": r["file"], "stratum": k, "p_incl": alloc[k] / len(recs)})
        if not items:
            raise ValueError("Nothing to sample - the chosen group of recordings is empty.")
        rng.shuffle(items)  # present in random order so strata are not reviewed in blocks
        with run.lock:
            rounds = run.info.setdefault("rounds", [])
            rnd = {"round": len(rounds) + 1, "created": dt.datetime.now().isoformat(timespec="seconds"),
                   "pool": body.get("pool", "disagree"), "pool_label": POOLS.get(body.get("pool"), ""),
                   "fields": fields, "allocation": body.get("allocation", "proportional"),
                   "n_requested": int(body.get("n") or 0), "seed": seed, "rules": dict(run.rules()),
                   "items": items}
            rounds.append(rnd)
            run.save_info()
        return {"round": rnd["round"], "n": len(items)}

    def api_rounds(self, body):
        run = self._need_run()
        out = []
        for rd in run.info.get("rounds", []):
            lab = sum(1 for it in rd["items"] if it["file"] in run.labels)
            out.append({"round": rd["round"], "created": rd["created"], "pool_label": rd.get("pool_label", ""),
                        "fields": rd.get("fields", []), "n": len(rd["items"]), "labelled": lab})
        return {"rounds": out}

    def api_round_items(self, body):
        run = self._need_run()
        rounds = run.info.get("rounds", [])
        k = int(body.get("round") or len(rounds))
        rd = next((x for x in rounds if x["round"] == k), None)
        if not rd:
            raise ValueError("No such validation round.")
        items = []
        for it in rd["items"]:
            i = run.index.get(it["file"])
            if i is None:
                continue
            x = self.item(run, i)
            x["stratum"] = it["stratum"]
            items.append(x)
        return {"round": k, "items": items, "pool_label": rd.get("pool_label", "")}

    def api_label(self, body):
        run = self._need_run()
        i = int(body["id"])
        rec = run.records[i]
        validator = (body.get("validator") or "").strip()[:40]
        if validator != self.settings.get("validator"):
            self.settings.update(validator=validator)
        run.add_label(rec["file"], body.get("label", ""), validator, body.get("round"))
        return {"item": self.item(run, i), "run": self.run_summary()}

    def api_save_now(self, body):
        """'Done' in the Validate tab: write the results file now, including all labels."""
        run = self._need_run()
        path = run.write_results()
        out = {"path": path, "file": os.path.basename(path), "folder": str(run.dir),
               "n_labels": len(run.labels)}
        if body.get("round") is not None:
            rd = next((x for x in run.info.get("rounds", []) if x["round"] == int(body["round"])), None)
            if rd:
                out["round_n"] = len(rd["items"])
                out["round_open"] = sum(1 for it in rd["items"] if it["file"] not in run.labels)
        return out

    def api_quit(self, body):
        """Stop the app (from the Quit button). Results with unsaved labels are written first."""
        if self.job and self.job.state == "running":
            if not body.get("force"):
                return {"need_confirm": "job"}
            self.job.kill()
        run = self.run
        if run and run.dirty:
            run.write_results()
        try:
            if json.loads(INSTANCE.read_text("utf-8")).get("pid") == os.getpid():
                INSTANCE.unlink()  # our own small status file
        except (OSError, ValueError):
            pass
        log.info("quit from the page")
        threading.Thread(target=lambda: (time.sleep(0.5), os._exit(0)), daemon=True).start()
        return {"ok": True}

    def api_examples(self, body):
        return {"examples": [{"i": i, "label": e["label"], "caption": e["caption"], "duration": e["duration"],
                              "fmax": e["fmax"]} for i, e in enumerate(EXAMPLES)]}

    def api_prefs(self, body):
        if "spec" in body:
            self.settings.update(spec=body["spec"])
        if "guide_seen" in body:
            self.settings.update(guide_seen=bool(body["guide_seen"]))
        return {"ok": True}

    # ---- threshold tab ------------------------------------------------------------
    def api_threshold(self, body):
        run = self._need_run()
        base = run.rules()
        rules = dict(base, brt_threshold=float(body.get("threshold", base["brt_threshold"])),
                     borderline_rule=body.get("borderline_rule", base.get("borderline_rule", "not_good")))

        def counts(rl):
            c = Counter()
            for r in run.records:
                k = run.classify(r, rl)
                if k["status"] == "ok":
                    c[k["category"]] += 1
                    c["brt_good"] += k["brt_class"] == "Good"
                    c["ok"] += 1
            return c
        now, new = counts(base), counts(rules)
        # validated recordings: BRT probability + manual label
        val, src = [], Counter()
        round_of = {}
        for rd in run.info.get("rounds", []):
            for it in rd["items"]:
                round_of.setdefault(it["file"], rd.get("pool_label", ""))
        for f, lab in run.labels.items():
            o = run.outputs.get(f)
            if lab["label"] in ("Good", "Bad") and o and o.get("ok"):
                val.append({"p": o["brt_p_good"], "label": lab["label"], "id": run.index.get(f),
                            "name": os.path.basename(f)})
                src[round_of.get(f, "Opened from the Results tab")] += 1
        grid = [round(0.005 * k, 3) for k in range(1, 200)]
        curve = []
        n_good = sum(1 for v in val if v["label"] == "Good")
        for t in grid:
            sel = [v for v in val if v["p"] >= t]
            bad = sum(1 for v in sel if v["label"] == "Bad")
            g = sum(1 for v in sel if v["label"] == "Good")
            curve.append({"t": t, "n_sel": len(sel), "clean": g / len(sel) if sel else None,
                          "recall": g / n_good if n_good else None})
        target = float(body.get("target", 0.98))  # lowest acceptable clean rate
        min_n = int(body.get("min_n", 10))
        ok = [c for c in curve if c["clean"] is not None and c["clean"] >= target - 1e-12 and c["n_sel"] >= min_n]
        ok.sort(key=lambda c: (-(c["recall"] or 0), -(c["clean"] or 0), c["t"]))
        here = next((c for c in curve if abs(c["t"] - rules["brt_threshold"]) < 1e-9), None)
        if here is None:
            sel = [v for v in val if v["p"] >= rules["brt_threshold"]]
            bad = sum(1 for v in sel if v["label"] == "Bad")
            g = sum(1 for v in sel if v["label"] == "Good")
            here = {"t": rules["brt_threshold"], "n_sel": len(sel), "clean": g / len(sel) if sel else None,
                    "recall": g / n_good if n_good else None}
        hist = [{"lo": i / 50, "hi": (i + 1) / 50, "Good": 0, "Borderline": 0, "Bad": 0} for i in range(50)]
        for r in run.records:
            o = run.outputs.get(r["file"])
            if o and o.get("ok"):
                pg, pb = o["ord_p_good"], o["ord_p_bad"]
                oc = "Bad" if pb >= base["ord_bad_cut"] else ("Good" if pg >= base["ord_good_cut"] else "Borderline")
                hist[min(49, int(o["brt_p_good"] * 50))][oc] += 1
        return {"current": base, "proposed": rules, "trained": run.info.get("trained_rules", {}), "hist": hist,
                "now": dict(now), "new": dict(new), "validated": val, "sources": dict(src), "curve": curve,
                "here": here, "suggested": ok[0] if ok else None, "n_validated": len(val), "n_val_good": n_good}

    def api_apply_threshold(self, body):
        run = self._need_run()
        base = run.rules()
        rules = dict(base, brt_threshold=round(float(body["threshold"]), 4),
                     borderline_rule=body.get("borderline_rule", base.get("borderline_rule", "not_good")))
        if rules == base:
            raise ValueError("These are already the rules in the current results file.")
        stem = "classifications"
        tag = f"brt-{rules['brt_threshold']:.3f}" + ("" if rules["borderline_rule"] == "not_good"
                                                      else "_borderline-" + rules["borderline_rule"])
        fname = f"{stem}_{tag}.{run.info.get('format', 'csv')}"
        k = 2
        while (run.dir / fname).exists():
            fname = f"{stem}_{tag}_{k}.{run.info.get('format', 'csv')}"
            k += 1
        with run.lock:
            run.write_results(fname, rules)
            run.info["applied_rules"] = rules
            run.info["results_file"] = fname
            run.info.setdefault("versions", []).append(
                {"file": fname, "rules": rules, "created": dt.datetime.now().isoformat(timespec="seconds")})
            run.save_info()
        return {"file": fname, "run": self.run_summary()}


APP = None
TOKEN = secrets.token_urlsafe(24)
PORT = 0
HTML_PAGE = '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>ARU Noise Classifier</title>\n<link rel="icon" href="/icon.svg?t=__TOKEN__">\n<style>\n:root{color-scheme:light;--bg:#fff;--ink:#1b1f1d;--ink2:#5b6560;--ink3:#8a938e;--line:#e3e7e4;--soft:#f5f7f6;--soft2:#eef2f0;\n--acc:#1f6f5c;--acc2:#185a4a;--accsoft:#e6f2ee;--good:#0aac23;--goodink:#006c10;--warn:#fbb315;--warnink:#8a5a00;--bad:#dc3c3d;--badink:#a51f20;\n--s1:#257de0;--s2:#f47230;--grid:#e7e7e7;--axis:#c2c2c2;--r:10px;\nfont-family:"Adwaita Sans","Inter","Cantarell",system-ui,-apple-system,"Segoe UI",sans-serif;font-size:15px;color:var(--ink);background:var(--bg)}\n*{box-sizing:border-box}body{margin:0;background:var(--bg)}\ncode,.mono{font-family:"Adwaita Mono","JetBrains Mono","DejaVu Sans Mono",monospace;font-size:.88em}\nheader{display:flex;align-items:center;gap:14px;padding:14px 28px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#fff;z-index:20}\nheader img{width:34px;height:34px}header h1{font-size:18px;margin:0;font-weight:700;letter-spacing:-.01em}\nheader .ver{color:var(--ink3);font-size:12px;margin-left:4px;font-weight:400}\n.hchips{margin-left:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}\n.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:13px;border:1px solid var(--line);background:#fff;color:var(--ink2);white-space:nowrap}\n.chip .dot{width:8px;height:8px;border-radius:50%;background:var(--ink3)}\n.chip.ok .dot{background:var(--good)}.chip.warn .dot{background:var(--warn)}.chip.err .dot{background:var(--bad)}\n.chip.ok{color:var(--goodink)}.chip.err{color:var(--badink)}.chip.warn{color:var(--warnink)}\nnav{display:flex;gap:4px;padding:10px 28px 0;border-bottom:1px solid var(--line);background:#fff;position:sticky;top:63px;z-index:19;overflow-x:auto}\nnav button{border:0;background:none;padding:10px 16px 12px;font:inherit;color:var(--ink2);cursor:pointer;border-bottom:3px solid transparent;display:flex;gap:8px;align-items:center;white-space:nowrap}\nnav button .n{display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;background:var(--soft2);font-size:12px;font-weight:700;color:var(--ink2)}\nnav button.on{color:var(--acc);border-bottom-color:var(--acc);font-weight:600}nav button.on .n{background:var(--acc);color:#fff}\nnav button:hover{color:var(--ink)}\nmain{max-width:1180px;margin:0 auto;padding:22px 28px 80px}\nsection.tab{display:none}section.tab.on{display:block}\n.intro{color:var(--ink2);margin:0 0 18px;max-width:880px;line-height:1.5}\n.intro b{color:var(--ink)}\n.card{border:1px solid var(--line);border-radius:var(--r);padding:18px 20px;margin:0 0 16px;background:#fff}\n.card h2{font-size:16px;margin:0 0 4px;display:flex;align-items:center;gap:10px}\n.card h2 .step{display:inline-grid;place-items:center;width:24px;height:24px;border-radius:7px;background:var(--accsoft);color:var(--acc);font-size:13px}\n.card .sub{color:var(--ink2);margin:0 0 14px;font-size:14px;line-height:1.45}\n.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}\n.grow{flex:1;min-width:240px}\nlabel.f{display:block;font-size:13px;font-weight:600;color:var(--ink2);margin:12px 0 5px}\ninput[type=text],input[type=number],select{font:inherit;border:1px solid #cfd6d2;border-radius:8px;padding:8px 10px;background:#fff;color:var(--ink);min-height:38px}\ninput[type=text]:focus,input[type=number]:focus,select:focus{outline:2px solid var(--accsoft);border-color:var(--acc)}\ninput.path{width:100%;font-family:"Adwaita Mono","DejaVu Sans Mono",monospace;font-size:13px}\nbutton.b{font:inherit;border:1px solid #cfd6d2;background:#fff;color:var(--ink);border-radius:8px;padding:8px 14px;cursor:pointer;min-height:38px;display:inline-flex;align-items:center;gap:6px;white-space:nowrap}\nbutton.b:hover{background:var(--soft)}button.b:disabled{opacity:.45;cursor:default}\nbutton.p{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}button.p:hover{background:var(--acc2)}\nbutton.big{padding:11px 22px;font-size:16px}\nbutton.ghost{border-color:transparent;background:none;color:var(--acc);padding:6px 8px;min-height:auto}\nbutton.ghost:hover{background:var(--accsoft)}\nbutton.danger{color:var(--badink);border-color:#f0c9c9}\ndetails.ex{margin:8px 0 0;font-size:14px;color:var(--ink2)}\ndetails.ex summary{cursor:pointer;color:var(--acc);list-style:none;display:inline-flex;align-items:center;gap:6px;font-size:13.5px}\ndetails.ex summary::-webkit-details-marker{display:none}\ndetails.ex summary:before{content:"?";display:inline-grid;place-items:center;width:17px;height:17px;border-radius:50%;border:1.5px solid var(--acc);font-size:11px;font-weight:700}\ndetails.ex[open] summary{margin-bottom:6px}\ndetails.ex div{background:var(--soft);border-radius:8px;padding:10px 14px;line-height:1.5;max-width:860px}\n.note{border-radius:8px;padding:10px 14px;font-size:14px;line-height:1.45;margin:10px 0;display:flex;gap:10px;align-items:flex-start}\n.note:before{font-weight:700;flex:none}\n.note.info{background:var(--accsoft);color:#18483c}.note.info:before{content:"ℹ"}\n.note.warn{background:#fff5dc;color:#6b4800}.note.warn:before{content:"⚠"}\n.note.err{background:#fdeaea;color:#7d1717}.note.err:before{content:"✕"}\n.note.ok{background:#e7f6e9;color:#0f5a1c}.note.ok:before{content:"✓"}\n.kv{display:grid;grid-template-columns:max-content 1fr;gap:6px 18px;font-size:14px;margin:8px 0 0}\n.kv dt{color:var(--ink2)}.kv dd{margin:0}\n.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}\n@media(max-width:900px){.grid2{grid-template-columns:1fr}}\n.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:4px 0 16px}\n.tile{border:1px solid var(--line);border-radius:var(--r);padding:12px 14px;cursor:default}\n.tile.click{cursor:pointer}.tile.click:hover{border-color:var(--acc)}\n.tile .v{font-size:26px;font-weight:700;letter-spacing:-.02em}.tile .l{font-size:13px;color:var(--ink2);display:flex;gap:6px;align-items:center}\n.sw{display:inline-block;width:10px;height:10px;border-radius:3px}\n.progress{height:10px;background:var(--soft2);border-radius:99px;overflow:hidden;margin:10px 0 6px}\n.progress div{height:100%;background:var(--acc);width:0;transition:width .3s}\npre.log{background:var(--soft);border-radius:8px;padding:10px;max-height:220px;overflow:auto;font-size:12px;white-space:pre-wrap;margin:8px 0 0}\ntable.t{border-collapse:collapse;width:100%;font-size:14px}\ntable.t th{text-align:left;font-weight:600;color:var(--ink2);font-size:12.5px;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap;position:sticky;top:0;background:#fff}\ntable.t td{padding:7px 10px;border-bottom:1px solid #f0f2f1;vertical-align:top}\ntable.t tr.click{cursor:pointer}table.t tr.click:hover td{background:var(--soft)}\n.tbl-wrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}\n.badge{display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border-radius:99px;font-size:12.5px;font-weight:600;white-space:nowrap}\n.badge.Good{background:#e7f6e9;color:var(--goodink)}.badge.Bad,.badge.Notgood{background:#fdeaea;color:var(--badink)}\n.badge.Borderline,.badge.Uncertain{background:#fff3d6;color:var(--warnink)}.badge.Unsure{background:var(--soft2);color:var(--ink2)}\n.badge.failed{background:var(--soft2);color:var(--ink2)}\n.badge:before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor}\n.seg{display:inline-flex;border:1px solid #cfd6d2;border-radius:8px;overflow:hidden}\n.seg label{padding:7px 14px;cursor:pointer;font-size:14px;border-right:1px solid #cfd6d2;display:flex;gap:6px;align-items:center}\n.seg label:last-child{border-right:0}.seg input{display:none}\n.seg label:has(input:checked){background:var(--accsoft);color:var(--acc);font-weight:600}\n.chk{display:flex;gap:8px;align-items:flex-start;padding:6px 0;cursor:pointer;font-size:14px}\n.chk input{margin-top:3px;accent-color:var(--acc)}\n.opt{border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:6px 0;display:flex;gap:10px;cursor:pointer;align-items:flex-start}\n.opt:has(input:checked){border-color:var(--acc);background:var(--accsoft)}\n.opt input{margin-top:4px;accent-color:var(--acc)}\n.opt .t1{font-weight:600}.opt .t2{font-size:13px;color:var(--ink2);margin-top:2px}.opt .cnt{margin-left:auto;font-weight:700;color:var(--ink2)}\n.filelist{max-height:300px;overflow:auto;border:1px solid var(--line);border-radius:8px;margin-top:8px}\n.filelist label{display:flex;gap:8px;padding:5px 10px;border-bottom:1px solid #f2f4f3;font-size:13px;font-family:"Adwaita Mono","DejaVu Sans Mono",monospace;cursor:pointer}\n.filelist label:hover{background:var(--soft)}\n.muted{color:var(--ink2)}.small{font-size:13px}.right{margin-left:auto}\n.hidden{display:none!important}\n/* validation cards */\n.vgrid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}\n@media(max-width:1000px){.vgrid{grid-template-columns:1fr}}\n.vcard{border:1px solid var(--line);border-radius:var(--r);padding:12px;background:#fff;transition:border-color .2s}\n.vcard.done{border-color:#b9dcc5}\n.vcard .hd{display:flex;gap:8px;align-items:baseline;margin-bottom:6px}\n.vcard .fn{font-family:"Adwaita Mono","DejaVu Sans Mono",monospace;font-size:13px;font-weight:600;word-break:break-all}\n.vcard .meta{font-size:12.5px;color:var(--ink2);margin-bottom:8px}\n.spec{position:relative;margin-left:34px;margin-bottom:20px;cursor:pointer;border:1px solid var(--line);border-radius:4px;background:#fff;aspect-ratio:900/220}\n.spec img{display:block;width:100%;height:100%;border-radius:4px}\n.spec .ph{position:absolute;top:0;bottom:0;width:2px;background:var(--s2);left:0;pointer-events:none;display:none}\n.spec .yl{position:absolute;left:-34px;width:30px;text-align:right;font-size:10.5px;color:var(--ink3);transform:translateY(50%)}\n.spec .xl{position:absolute;bottom:-17px;font-size:10.5px;color:var(--ink3);transform:translateX(-50%)}\n.spec .load{position:absolute;inset:0;display:grid;place-items:center;color:var(--ink3);font-size:13px}\n.player{display:flex;align-items:center;gap:10px;margin:4px 0 10px 34px}\n.player button{width:34px;height:34px;border-radius:50%;border:1px solid #cfd6d2;background:#fff;cursor:pointer;display:grid;place-items:center;font-size:14px}\n.player button:hover{background:var(--soft)}.player .tm{font-size:12.5px;color:var(--ink2);font-variant-numeric:tabular-nums}\n.lbtns{display:flex;gap:8px;flex-wrap:wrap}\n.lbtns button{flex:1;min-width:90px;font:inherit;font-weight:600;padding:9px 10px;border-radius:8px;cursor:pointer;background:#fff;border:1.5px solid #cfd6d2;color:var(--ink2)}\n.lbtns button.Good{border-color:#9fd6a8;color:var(--goodink)}.lbtns button.Good.on{background:var(--good);border-color:var(--good);color:#fff}\n.lbtns button.Bad{border-color:#efb3b3;color:var(--badink)}.lbtns button.Bad.on{background:var(--bad);border-color:var(--bad);color:#fff}\n.lbtns button.Borderline{border-color:#f2d58a;color:var(--warnink)}.lbtns button.Borderline.on{background:var(--warn);border-color:var(--warn);color:#0b0b0b}\n.lbtns button.Unsure{flex:.7}.lbtns button.Unsure.on{background:var(--ink2);border-color:var(--ink2);color:#fff}\n.lbtns button:hover{filter:brightness(.97)}\n.pred{font-size:12.5px;color:var(--ink2);margin:8px 0 0;padding-top:8px;border-top:1px dashed var(--line)}\n.pager{display:flex;gap:10px;align-items:center;justify-content:center;margin-top:16px}\n/* charts */\n.chart{position:relative}.chart svg{display:block;width:100%;height:auto;overflow:visible}\n.chart text{font-family:inherit;font-size:11px;fill:var(--ink2)}\n.legend{display:flex;gap:16px;font-size:13px;color:var(--ink2);margin:4px 0 6px;flex-wrap:wrap}\n.legend span{display:inline-flex;align-items:center;gap:6px}\n.tip{position:absolute;pointer-events:none;background:#fff;border:1px solid var(--line);box-shadow:0 4px 16px rgba(0,0,0,.08);border-radius:8px;padding:7px 10px;font-size:12.5px;white-space:nowrap;display:none;z-index:5}\ninput[type=range]{width:100%;accent-color:var(--acc)}\n.impact td:nth-child(n+2){text-align:right;font-variant-numeric:tabular-nums}\n.big-num{font-size:34px;font-weight:700;color:var(--acc);font-variant-numeric:tabular-nums;width:120px}\n/* dialogs */\n.scrim{position:fixed;inset:0;background:rgba(20,30,26,.32);display:grid;place-items:center;z-index:100;padding:20px}\n.dlg{background:#fff;border-radius:14px;box-shadow:0 20px 60px rgba(0,0,0,.25);width:min(640px,100%);max-height:90vh;display:flex;flex-direction:column}\n.dlg.wide{width:min(1000px,100%)}\n.dlg h3{margin:0;padding:18px 22px 6px;font-size:17px}.dlg .body{padding:6px 22px 14px;overflow:auto;line-height:1.5}\n.dlg .foot{padding:12px 22px 18px;display:flex;gap:10px;justify-content:flex-end;border-top:1px solid var(--line)}\n.fb-list{border:1px solid var(--line);border-radius:8px;height:340px;overflow:auto;margin-top:8px}\n.fb-list div{padding:7px 12px;cursor:pointer;display:flex;gap:8px;align-items:center;border-bottom:1px solid #f2f4f3}\n.fb-list div:hover{background:var(--soft)}.fb-list div.sel{background:var(--accsoft)}\n.fb-places{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px}\n.crumb{font-family:"Adwaita Mono","DejaVu Sans Mono",monospace;font-size:12.5px;color:var(--ink2);word-break:break-all}\n#resTable td:nth-child(3){white-space:nowrap}#resTable td:nth-child(2){word-break:break-all;min-width:160px}\n.wtag{display:inline-block;font-size:12px;color:var(--warnink);background:#fff3d6;border-radius:6px;padding:1px 6px;margin:2px 2px 0 0;white-space:nowrap}\n#resTable td:last-child{min-width:170px}\n#toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%);background:#1b1f1d;color:#fff;padding:10px 18px;border-radius:10px;font-size:14px;z-index:200;display:none;max-width:80vw}\n.switch{display:inline-flex;align-items:center;gap:10px;cursor:pointer}\n.switch input{appearance:none;width:42px;height:24px;border-radius:99px;background:#cfd6d2;position:relative;cursor:pointer;transition:.2s;margin:0}\n.switch input:before{content:"";position:absolute;width:18px;height:18px;border-radius:50%;background:#fff;top:3px;left:3px;transition:.2s}\n.switch input:checked{background:var(--acc)}.switch input:checked:before{left:21px}\n.banner{border-radius:var(--r);padding:12px 16px;margin-bottom:16px;display:flex;gap:12px;align-items:center}\n.banner.demo{background:#fff5dc;border:1px solid #f4dc9b;color:#6b4800}\n.help h3{margin:22px 0 6px;font-size:16px}.help p,.help li{line-height:1.55;color:#2c3330;max-width:860px}\n.help dl dt{font-weight:600;margin-top:10px}.help dl dd{margin:2px 0 0 0;color:var(--ink2);max-width:820px;line-height:1.5}\n\n.qm{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;border:1.5px solid var(--acc);color:var(--acc);background:#fff;font-size:11px;font-weight:700;line-height:1;cursor:pointer;padding:0;vertical-align:middle;margin-left:4px;font-family:inherit;flex:none}\n.qm:hover,.qm.on{background:var(--acc);color:#fff}\n.pop{position:absolute;z-index:150;max-width:340px;background:#fff;border:1px solid var(--line);box-shadow:0 8px 28px rgba(0,0,0,.14);border-radius:10px;padding:10px 14px;font-size:13.5px;line-height:1.5;color:var(--ink);font-weight:400}\n.modelstrip{display:flex;align-items:center;gap:10px;padding:8px 14px;border:1px solid var(--line);border-radius:var(--r);background:var(--soft);margin-bottom:16px;font-size:14px;color:var(--ink2)}\n.subbox{background:var(--soft);border-radius:8px;padding:10px 14px;margin-top:8px}\n.pools{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px}\n.pools .opt{margin:0}\n.thr-grid{display:grid;grid-template-columns:330px minmax(0,1fr);grid-template-areas:"thr fig" "val fig" "imp fig" "app fig";grid-template-rows:auto auto auto 1fr;column-gap:16px;align-items:start}\n.thr-grid .card{padding:14px 16px;margin-bottom:12px}\n.thr-grid .card h2{margin-bottom:6px}\n#cThr{grid-area:thr}#cVal{grid-area:val}#cImp{grid-area:imp}#cApp{grid-area:app}\n#cFig{grid-area:fig;position:sticky;top:118px}\n@media(max-width:900px){.thr-grid{grid-template-columns:minmax(0,1fr);grid-template-areas:"thr" "fig" "val" "imp" "app";grid-template-rows:none}#cFig{position:static}}\n.slider-wrap{margin:2px calc(14 / 900 * 100%) 2px calc(56 / 900 * 100%)}\n.metric{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:6px 0}\n.metric>div{border:1px solid var(--line);border-radius:8px;padding:8px 10px}\n.metric b{font-size:22px;display:block;font-variant-numeric:tabular-nums}\n.metric span{font-size:12.5px;color:var(--ink2)}\ntable.compact td,table.compact th{padding:5px 6px}\n.linkb{background:none;border:0;color:var(--acc);font:inherit;cursor:pointer;padding:0;text-decoration:underline;text-underline-offset:2px}\n.exgrid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px}\n@media(max-width:800px){.exgrid{grid-template-columns:1fr}}\n.big-num{font-size:30px}\nbutton.small{font-size:13px;min-height:30px;padding:4px 10px}\n.guide p,.guide li{line-height:1.5}\n.spec{background:#440154}.spec .load{color:#d9d2ea}\n.chart svg.tf text{font-size:13px}\n#thrFig{user-select:none;-webkit-user-select:none;touch-action:none}\ninput.thrbox{font-size:28px;font-weight:700;color:var(--acc);width:130px;padding:2px 8px;font-variant-numeric:tabular-nums}\n</style>\n</head>\n<body>\n<header>\n  <img src="/icon.svg?t=__TOKEN__" alt="">\n  <h1>ARU Noise Classifier <span class="ver">v__VERSION__</span></h1>\n  <div class="hchips">\n    <span class="chip" id="chipLocal" title="Nothing leaves this computer"><span class="dot" style="background:var(--acc)"></span>Runs locally</span>\n    <span class="chip err hidden" id="chipEngine"><span class="dot"></span>Models: action needed</span>\n    <span class="chip hidden" id="chipJob"><span class="dot" style="background:var(--s1)"></span><span></span></span>\n    <span class="chip hidden" id="chipRun" title="Current results folder"><span class="dot" style="background:var(--ink3)"></span><span></span></span>\n    <button class="b small" id="btnQuit" onclick="quitApp()" title="Stop the app. Your results and labels are saved first.">Quit</button>\n  </div>\n</header>\n<nav id="nav">\n  <button data-tab="classify"><span class="n">1</span>Classify recordings</button>\n  <button data-tab="results"><span class="n">2</span>Results</button>\n  <button data-tab="validate"><span class="n">3</span>Validate</button>\n  <button data-tab="threshold"><span class="n">4</span>Threshold</button>\n  <button data-tab="help"><span class="n">?</span>Help</button>\n</nav>\n<main>\n\n<!-- =========================== 1 CLASSIFY =========================== -->\n<section class="tab" id="tab-classify">\n  <div class="modelstrip">\n    <div class="grow" id="modelLine">Models: …</div>\n    <button class="ghost" id="btnAbout" onclick="toggleAbout()">About the models</button>\n  </div>\n  <div id="modelErr"></div>\n  <div class="card hidden" id="aboutCard">\n    <div id="modelInfo"></div>\n    <div class="row" style="margin-top:12px">\n      <button class="b" onclick="loadModelFile()">Use a different model file…</button>\n      <button class="ghost" id="btnBuiltin" onclick="useBuiltin()">Go back to the built-in models</button>\n    </div>\n  </div>\n\n  <div class="card">\n    <h2><span class="step">1</span>Recordings</h2>\n    <div class="row"><input type="text" class="path grow" id="inFolder" placeholder="Folder with your recordings">\n      <button class="b" onclick="browseInto(\'inFolder\',\'Choose the folder with your recordings\',\'recordings\')">Browse…</button></div>\n    <div class="row" style="margin-top:10px;gap:18px">\n      <label class="chk"><input type="checkbox" id="recursive" checked> Include subfolders</label>\n      <span class="muted small">WAV and FLAC files <button class="qm" type="button" data-h="wavonly">?</button></span>\n      <button class="b p right" onclick="scan()">Find recordings</button>\n    </div>\n    <div id="scanInfo"></div>\n    <div id="selectBox" class="hidden">\n      <div class="seg" style="margin-top:12px">\n        <label><input type="radio" name="selmode" value="all" checked onchange="selMode()"> All recordings</label>\n        <label><input type="radio" name="selmode" value="some" onchange="selMode()"> Choose recordings</label>\n      </div>\n      <div id="chooser" class="hidden">\n        <div class="row" style="margin-top:10px"><input type="text" id="fileFilter" class="grow" placeholder="Type part of a folder or file name to filter, e.g. PSU101 or 202306" oninput="debounce(listFiles,250)()">\n          <button class="b" onclick="selectShown(true)">Select all shown</button><button class="b" onclick="selectShown(false)">Clear shown</button></div>\n        <div class="small muted" id="selCount" style="margin-top:6px"></div>\n        <div class="filelist" id="fileList"></div>\n      </div>\n    </div>\n  </div>\n\n  <div class="card">\n    <h2><span class="step">2</span>Where to save the results</h2>\n    <div class="row"><input type="text" class="path grow" id="outParent" placeholder="Folder for results" oninput="debounce(checkOut,300)()">\n      <button class="b" onclick="browseInto(\'outParent\',\'Choose where to save results\',\'output\').then(checkOut)">Browse…</button></div>\n    <div class="row" style="margin-top:12px;gap:22px;align-items:flex-end">\n      <div><label class="f" style="margin-top:0">New folder for this run</label>\n        <div class="row" style="gap:4px"><input type="text" id="runName" oninput="runNameTyped=true;debounce(checkOut,300)()" style="width:300px">\n        <button class="ghost small" onclick="newRunName(true)" title="Use a new default name">↻</button></div></div>\n      <div><label class="f" style="margin-top:0">File type <button class="qm" type="button" data-h="format">?</button></label>\n        <div class="seg"><label><input type="radio" name="fmt" value="csv" checked> CSV</label><label><input type="radio" name="fmt" value="xlsx"> Excel</label></div></div>\n    </div>\n    <div id="outCheck"></div>\n  </div>\n\n  <div class="card">\n    <h2><span class="step">3</span>Run</h2>\n    <div class="row" style="gap:16px">\n      <button class="b p big" id="btnRun" onclick="startRun()">Classify recordings</button>\n      <button class="b danger hidden" id="btnCancel" onclick="cancelJob()">Cancel</button>\n      <span class="right small muted">Workers <input type="number" id="workers" min="1" max="16" style="width:70px;min-height:32px;padding:4px 8px"> <button class="qm" type="button" data-h="workers">?</button></span>\n    </div>\n    <div id="runProgress" class="hidden">\n      <div class="progress"><div id="pbar"></div></div>\n      <div class="row small"><span id="ptext"></span><span class="right muted" id="peta"></span></div>\n      <details class="ex"><summary>Show details</summary><pre class="log" id="plog"></pre></details>\n    </div>\n    <div id="runDone"></div>\n  </div>\n</section>\n\n<!-- =========================== 2 RESULTS =========================== -->\n<section class="tab" id="tab-results">\n  <div id="resEmpty"></div>\n  <div id="resBody" class="hidden">\n    <div class="card">\n      <div class="row"><div class="grow"><div style="font-weight:700;font-size:16px" id="resName"></div><div class="small muted mono" id="resFile"></div></div>\n        <button class="b" onclick="api(\'open_folder\',{}).catch(err)">Open results folder</button>\n        <button class="b" onclick="openRun()">Open a previous run…</button></div>\n      <div class="small muted" id="resRules" style="margin-top:8px"></div>\n      <div id="resWarn"></div>\n    </div>\n    <div class="tiles" id="tiles"></div>\n    <div class="card">\n      <h2>Where the models agree and disagree <button class="qm" type="button" data-h="hist">?</button></h2>\n      <div class="legend"><span><i class="sw" style="background:var(--good)"></i>Ordinal model: Good</span><span><i class="sw" style="background:var(--warn)"></i>Ordinal model: Borderline</span><span><i class="sw" style="background:var(--bad)"></i>Ordinal model: Bad</span><span><i class="sw" style="width:14px;height:2px;border-radius:0;background:repeating-linear-gradient(90deg,var(--ink) 0 4px,transparent 4px 7px)"></i>BRT threshold</span></div>\n      <div class="chart" id="histChart"></div>\n      <div id="disList" class="small" style="margin-top:10px"></div>\n    </div>\n    <div class="card">\n      <h2>All recordings</h2>\n      <div class="row" style="margin:8px 0 10px">\n        <div class="seg" id="catSeg">\n          <label><input type="radio" name="cat" value="all" checked>All</label>\n          <label><input type="radio" name="cat" value="agree_good">Good (both)</label>\n          <label><input type="radio" name="cat" value="agree_bad">Bad (both)</label>\n          <label><input type="radio" name="cat" value="disagree">Disagree</label>\n          <label><input type="radio" name="cat" value="validated">Validated</label>\n          <label><input type="radio" name="cat" value="attention">Need attention</label>\n          <label><input type="radio" name="cat" value="failed">Failed</label>\n        </div>\n        <input type="text" id="resSearch" placeholder="Search file or folder" class="grow" style="max-width:300px" oninput="debounce(()=>loadTable(0),250)()">\n      </div>\n      <div class="tbl-wrap"><table class="t" id="resTable"></table></div>\n      <div class="pager" id="resPager"></div>\n      <p class="small muted">Click a row to see its spectrogram, listen, or label it.</p>\n    </div>\n  </div>\n</section>\n\n<!-- =========================== 3 VALIDATE =========================== -->\n<section class="tab" id="tab-validate">\n  <div id="valEmpty"></div>\n  <div id="valBody" class="hidden">\n  <div class="card">\n    <h2><span class="step">1</span>Choose recordings to check</h2>\n    <div class="row" style="gap:6px;margin:2px 0 4px"><span class="small muted">Recordings you have already labelled are never picked again.</span></div>\n    <div id="poolOpts" class="pools"></div>\n    <div class="row" style="gap:26px;align-items:flex-start;margin-top:10px">\n      <div><label class="f" style="margin-top:0">How many?</label>\n        <input type="number" id="nSample" min="1" value="40" style="width:100px" oninput="debounce(preview,300)()"></div>\n      <div class="grow"><label class="f" style="margin-top:0">Spread them across <span class="muted" style="font-weight:400">(optional, up to 4)</span> <button class="qm" type="button" data-h="strata">?</button></label>\n        <div id="fieldOpts"></div></div>\n    </div>\n    <button class="ghost small" id="btnMoreSamp" onclick="$(\'#moreSamp\').classList.toggle(\'hidden\')">More options</button>\n    <div id="moreSamp" class="hidden subbox">\n      <div class="row" style="gap:18px">\n        <div class="seg"><label><input type="radio" name="alloc" value="proportional" checked onchange="preview()">Bigger groups get more</label><label><input type="radio" name="alloc" value="equal" onchange="preview()">Same number per group</label></div>\n        <label class="chk"><input type="checkbox" id="atLeastOne" checked onchange="preview()"> At least one from every group</label>\n        <span class="small">Random seed <input type="number" id="seed" style="width:120px;min-height:32px;padding:4px 8px" placeholder="automatic" oninput="debounce(preview,300)()"> <button class="qm" type="button" data-h="seed">?</button></span>\n      </div>\n      <div class="small muted" id="exampleFolder" style="margin-top:8px"></div>\n    </div>\n    <div id="previewBox" style="margin-top:10px"></div>\n    <div class="row" style="margin-top:12px"><button class="b p big" onclick="draw()">Validate these recordings</button></div>\n  </div>\n\n  <div class="card" id="reviewCard">\n    <h2><span class="step">2</span>Listen, look and label</h2>\n    <div class="row" style="gap:14px">\n      <select id="roundSel" onchange="loadRound()"></select>\n      <div class="grow"><div class="progress" style="margin:0"><div id="vbar"></div></div></div>\n      <span class="small muted" id="vcount"></span>\n      <button class="b p" onclick="doneValidating()">Done</button>\n    </div>\n    <div class="row" style="gap:18px;margin-top:12px;align-items:center">\n      <button class="b" onclick="showGuide(false)">What counts as Good or Bad?</button>\n      <button class="b" onclick="showGuide(true)">Example recordings</button>\n      <span class="small">Your initials <input type="text" id="validator" style="width:80px;min-height:32px;padding:4px 8px" maxlength="20"></span>\n      <label class="chk" style="padding:0"><input type="checkbox" id="blind" checked onchange="renderCards()"> Hide model predictions while labelling</label><button class="qm" type="button" data-h="blind" style="margin-left:-12px">?</button>\n      <button class="ghost small right" onclick="$(\'#viewOpts\').classList.toggle(\'hidden\')">Display ▾</button>\n    </div>\n    <div id="viewOpts" class="hidden subbox row" style="gap:18px">\n      <span class="small">Pitch range <select id="fmax" onchange="specPrefs()"><option value="4000">0–4 kHz</option><option value="8000">0–8 kHz</option><option value="12000" selected>0–12 kHz</option><option value="full">Full range</option></select></span>\n      <span class="small">Brightness <select id="contrast" onchange="specPrefs()"><option value="fixed">Same scale for all</option><option value="auto">Adjust to each recording</option></select> <button class="qm" type="button" data-h="contrast">?</button></span>\n      <span class="small muted">Click a spectrogram to play from that point. <button class="qm" type="button" data-h="spec">?</button></span>\n    </div>\n    <div id="vWarn"></div>\n    <div class="vgrid" id="cards"></div>\n    <div class="pager" id="vPager"></div>\n    <div class="row" style="justify-content:center;margin-top:14px" id="vDoneRow"><button class="b p" onclick="doneValidating()">Done – save my labels</button></div>\n  </div>\n  </div>\n</section>\n\n<!-- =========================== 4 THRESHOLD =========================== -->\n<section class="tab" id="tab-threshold">\n  <div id="thrEmpty"></div>\n  <div id="thrBody" class="hidden">\n  <div class="thr-grid">\n      <div class="card" id="cThr">\n        <h2>BRT threshold <button class="qm" type="button" data-h="threshold">?</button></h2>\n        <div class="row" style="gap:12px;margin-top:4px">\n          <input type="number" id="thrBox" class="thrbox" min="0.01" max="0.995" step="0.005" onchange="setThr(this.value)" aria-label="BRT threshold">\n          <span class="hidden" id="thrNum"></span>\n        </div>\n        <div class="small" id="thrPresets" style="margin-top:6px;line-height:1.9"></div>\n      </div>\n      <div class="card" id="cVal">\n        <h2>Checked against your labels</h2>\n        <div id="valReadout"></div>\n      </div>\n      <div class="card" id="cImp">\n        <h2>What would change</h2>\n        <table class="t impact compact" id="impact"></table>\n      </div>\n      <div class="card" id="cApp">\n        <button class="b p big" id="btnApply" onclick="applyThr()" style="width:100%;justify-content:center">Re-classify with this threshold</button>\n        <div class="small muted" style="margin-top:6px">Writes a new results file; the current one is kept. <button class="qm" type="button" data-h="apply">?</button></div>\n        <button class="ghost small" style="margin-top:6px" onclick="$(\'#thrMore\').classList.toggle(\'hidden\')">More options</button>\n        <div id="thrMore" class="hidden">\n          <label class="f">When the ordinal model says Borderline</label>\n          <select id="bRule" onchange="thrChanged()" style="width:100%"><option value="not_good">count it as Bad (as in BRT training)</option><option value="good">count it as Good</option><option value="review">flag it as a disagreement</option></select>\n          <label class="f">Lowest acceptable clean rate <button class="qm" type="button" data-h="target">?</button></label>\n          <div class="row" style="gap:6px"><input type="number" id="target" min="50" max="100" step="0.5" style="width:90px" onchange="thrChanged()"> <span>%</span></div>\n        </div>\n      </div>\n      <div class="card" id="cFig">\n        <div class="legend" style="margin-top:0"><span><i class="sw" style="background:var(--good)"></i>Ordinal: Good</span><span><i class="sw" style="background:var(--warn)"></i>Ordinal: Borderline</span><span><i class="sw" style="background:var(--bad)"></i>Ordinal: Bad</span><span><i class="sw" style="background:var(--accsoft);border:1px solid #b8d9cf"></i>Accepted as Good by the BRT</span></div>\n        <div class="chart" id="thrFig"></div>\n        <div class="slider-wrap"><input type="range" id="thr" min="0" max="1" step="0.005" oninput="thrChanged()" aria-label="BRT threshold"></div>\n        <div class="small muted" style="text-align:center">Drag the slider, or click or drag on the chart, to move the threshold.</div>\n      </div>\n  </div>\n  </div>\n</section>\n\n<!-- =========================== HELP =========================== -->\n<section class="tab help" id="tab-help">\n  <div class="card">\n    <h3 style="margin-top:0">The workflow</h3>\n    <ol>\n      <li><b>Classify recordings</b>: choose a folder of recordings and where to save the results. Both models score every recording; the results go into a new folder.</li>\n      <li><b>Results</b>: recordings both models call Good are your clean set. Recordings the models disagree on are flagged.</li>\n      <li><b>Validate</b>: listen to and look at a random sample and label each one Good or Bad. Your labels replace the models\' verdict for those recordings. Press <b>Done</b> when you finish to update the results file.</li>\n      <li><b>Threshold</b> (optional): see how the BRT\'s threshold performs against your labels, choose a new one, and re-classify. You can repeat steps 3–4 in rounds.</li>\n    </ol>\n    <h3>Terms</h3>\n    <dl>\n      <dt>Ordinal model</dt><dd>A statistical model (R package <i>ordinal</i>) that predicts three ordered classes, Good, Borderline and Bad, from five sound measurements. Two cut-offs from training turn its probabilities into a class: Bad if P(Bad) ≥ the Bad cut-off, otherwise Good if P(Good) ≥ the Good cut-off, otherwise Borderline. Site differences are set to the average site.</dd>\n      <dt>BRT (boosted regression tree)</dt><dd>A machine-learning model (R package <i>gbm</i>) trained to separate Good from Bad (Borderline and Bad were combined in training). It gives one probability that a recording is Good.</dd>\n      <dt>Sound measurements (covariates)</dt><dd>Five numbers computed from the first 3 minutes of each recording: low-frequency ratio, loudness (RMS), background noise in the bird band, low-frequency power and low-frequency entropy. They are measured exactly as in <code>03_covariate_prep.R</code> with Ruido 1.1.1.</dd>\n      <dt>Good / Bad (your labels)</dt><dd>Good: birds singing during the recording could be detected and identified for most of it. Bad: wind, rain, traffic, insects, frogs or equipment problems cover much of it. In doubt, Bad.</dd>\n      <dt>Needs attention</dt><dd>A recording that is not 16-bit, is shorter than 3 minutes, or has a measurement outside the range seen in training. It is classified as usual, but the result is less reliable.</dd>\n      <dt>Threshold</dt><dd>The probability at or above which the BRT calls a recording Good.</dd>\n      <dt>Disagreement</dt><dd>One model says Good and the other says Bad. An ordinal Borderline counts as Bad, as when the BRT was trained.</dd>\n      <dt>Clean rate</dt><dd>Of the labelled recordings the BRT accepts as Good, the share you said were Good. Higher is better.</dd>\n      <dt>Good kept</dt><dd>Of the recordings you said were Good, the share the BRT accepts. Higher is better.</dd>\n      <dt>Spread across groups (stratified sample)</dt><dd>The sample is drawn separately within groups (for example sites) so that every group is represented.</dd>\n      <dt>Spectrogram</dt><dd>A picture of sound: time runs left to right, pitch bottom to top, and colour shows loudness, from dark blue (quiet) to bright yellow (loud).</dd>\n    </dl>\n    <h3>Your data stays yours</h3>\n    <ul>\n      <li>The app runs entirely on this computer. The page is only served to this computer, and the browser is told not to contact any other address.</li>\n      <li>Recordings are opened <b>read-only</b>. After each run the app checks that every recording\'s size and modification time are unchanged.</li>\n      <li>The app never deletes or moves your files. It writes only inside the results folder it created, plus its own settings and picture cache. A new threshold writes a new results file; validation updates the current one.</li>\n    </ul>\n    <h3>Files in a results folder</h3>\n    <dl>\n      <dt>classifications.csv / .xlsx</dt><dd>One row per recording: details, measurements, both models\' probabilities and classes, your label if any, and the final class with where it came from (<i>class_source</i>).</dd>\n      <dt>classifications_brt-0.850.csv</dt><dd>Written when you re-classify with a new threshold.</dd>\n      <dt>validation_log.csv</dt><dd>Every label you give, with time, initials and batch; changes are added, never overwritten.</dd>\n      <dt>run_info.json</dt><dd>Settings, models used, software versions, samples drawn (with their random seeds) and the integrity check.</dd>\n      <dt>recordings.jsonl, model_outputs.jsonl, failed_files.csv</dt><dd>Working files that let an interrupted run carry on where it stopped.</dd>\n    </dl>\n    <h3>Limits</h3>\n    <ul>\n      <li>WAV and FLAC files are classified. The R protocol reads WAV (<code>tuneR::readWave</code>); FLAC is lossless, so the app decodes it to exactly the samples of the WAV it was made from and the measurements are identical. Other formats (MP3, Ogg) are lossy and are skipped. FLAC cannot store 32-bit float audio.</li>\n      <li>Loudness (RMS) is computed on raw sample values, so it depends on bit depth: 24-bit recordings give values about 256 times larger than 16-bit. Such files are flagged.</li>\n      <li>Recorder details (model, serial, date) are read from Song Meter, GUANO and AudioMoth headers and from file names. Anything not found stays blank.</li>\n    </ul>\n    <h3>Stopping the app</h3>\n    <p>Press <b>Quit</b> at the top right. If you just close the browser tab, the app stops by itself after 20 minutes without activity (never during a run). Start it again from its icon.</p>\n  </div>\n</section>\n</main>\n<div id="toast"></div>\n<div id="pop" class="pop hidden" role="tooltip"></div>\n<script>\n"use strict";\nconst T = "__TOKEN__";\nlet S = {}, curTab = "classify", runNameTyped = false, polling = null;\nconst $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];\nconst esc = s => String(s ?? "").replace(/[&<>"\']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",\'"\':"&quot;","\'":"&#39;"}[c]));\nconst fmtN = n => (n ?? 0).toLocaleString();\nconst pct = (x, d = 1) => x == null ? "–" : (100 * x).toFixed(d) + "%";\nconst timers = {};\nfunction debounce(fn, ms) { return (...a) => { clearTimeout(timers[fn.name || fn]); timers[fn.name || fn] = setTimeout(() => fn(...a), ms); }; }\nasync function api(name, body = {}) {\n  const r = await fetch("/api/" + name, {method: "POST", headers: {"X-Token": T, "Content-Type": "application/json"}, body: JSON.stringify(body)});\n  let j; try { j = await r.json(); } catch (e) { j = {error: "Unexpected response from the app"}; }\n  if (!r.ok) throw new Error(j.error || r.statusText);\n  return j;\n}\nfunction toast(msg, ms = 3200) { const t = $("#toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(toast.h); toast.h = setTimeout(() => t.style.display = "none", ms); }\nfunction err(e) { dialog("Something went wrong", `<p>${esc(e.message || e)}</p>`, [{label: "OK", primary: true}]); }\nfunction note(kind, html) { return `<div class="note ${kind}"><div>${html}</div></div>`; }\nfunction badge(v) { if (!v) return ""; const c = v.replace(/\\s/g, ""); return `<span class="badge ${esc(c)}">${esc(v)}</span>`; }\n\n/* ---------- dialogs ---------- */\nfunction dialog(title, html, buttons, wide) {\n  return new Promise(res => {\n    const sc = document.createElement("div"); sc.className = "scrim";\n    sc.innerHTML = `<div class="dlg ${wide ? "wide" : ""}" role="dialog" aria-modal="true"><h3>${esc(title)}</h3><div class="body">${html}</div><div class="foot"></div></div>`;\n    const foot = $(".foot", sc);\n    (buttons || [{label: "OK", primary: true}]).forEach(b => {\n      const el = document.createElement("button"); el.className = "b" + (b.primary ? " p" : "") + (b.danger ? " danger" : "");\n      el.textContent = b.label; el.onclick = () => { const v = b.collect ? b.collect(sc) : b.value; sc.remove(); res(v); }; foot.appendChild(el);\n    });\n    sc.addEventListener("click", e => { if (e.target === sc) { sc.remove(); res(undefined); } });\n    document.addEventListener("keydown", function k(e) { if (e.key === "Escape") { sc.remove(); res(undefined); document.removeEventListener("keydown", k); } });\n    document.body.appendChild(sc); sc._dlg = true; res.sc = sc;\n    dialog.last = sc;\n  });\n}\nasync function pickFolder(title, start, purpose) {\n  let cur = start || "", sel = null, data = null;\n  const p = dialog(title, `<div class="fb-places" id="fbPlaces"></div><div class="row"><button class="b" id="fbUp">↑ Up</button><input type="text" class="path grow" id="fbPath"><button class="b" id="fbGo">Go</button></div>\n    <div class="fb-list" id="fbList"></div><div class="small muted" id="fbInfo" style="margin-top:6px"></div>`,\n    [{label: "Cancel"}, {label: "Choose this folder", primary: true, value: "__choose__"}], true);\n  const sc = dialog.last;\n  async function go(path) {\n    try { data = await api("browse", {path, purpose}); } catch (e) { toast(e.message); return; }\n    cur = data.path; $("#fbPath", sc).value = cur;\n    $("#fbPlaces", sc).innerHTML = data.places.map(pl => `<button class="b small" data-p="${esc(pl.path)}">${pl.drive ? "💾 " : ""}${esc(pl.name)}</button>`).join("");\n    $$("#fbPlaces button", sc).forEach(b => b.onclick = () => go(b.dataset.p));\n    $("#fbList", sc).innerHTML = data.dirs.length ? data.dirs.map(d => `<div data-p="${esc(d.path)}">📁 ${esc(d.name)}</div>`).join("") : `<div class="muted" style="cursor:default">No subfolders</div>`;\n    $$("#fbList div[data-p]", sc).forEach(el => { el.ondblclick = () => go(el.dataset.p); el.onclick = () => go(el.dataset.p); });\n    let info = [];\n    if (purpose === "recordings") info.push(data.n_audio ? `${fmtN(data.n_audio)} audio files directly in this folder` : "No audio files directly in this folder (subfolders are included later)");\n    if (purpose === "output") info.push(data.writable ? "You can save here." : "⚠ You do not have permission to save in this folder.");\n    if (purpose === "bundle") info.push(data.is_bundle ? "✓ This folder contains aru_noise_models.json." : "No aru_noise_models.json in this folder.");\n    if (purpose === "run") info.push(data.is_run ? "✓ This is a results folder from this app." : "Not a results folder from this app.");\n    $("#fbInfo", sc).textContent = info.join(" · ");\n  }\n  $("#fbUp", sc).onclick = () => data && data.parent && go(data.parent);\n  $("#fbGo", sc).onclick = () => go($("#fbPath", sc).value);\n  $("#fbPath", sc).onkeydown = e => { if (e.key === "Enter") go(e.target.value); };\n  go(cur);\n  const v = await p;\n  return v === "__choose__" ? cur : null;\n}\nasync function browseInto(id, title, purpose) { const v = await pickFolder(title, $("#" + id).value, purpose); if (v) $("#" + id).value = v; return v; }\n\n/* ---------- tabs & state ---------- */\nfunction showTab(t) {\n  curTab = t; $$("nav button").forEach(b => b.classList.toggle("on", b.dataset.tab === t));\n  $$("section.tab").forEach(s => s.classList.toggle("on", s.id === "tab-" + t));\n  history.replaceState(null, "", "?t=" + T + "#" + t);\n  window.scrollTo(0, 0);\n  ({classify: renderClassify, results: loadResults, validate: loadValidate, threshold: loadThreshold})[t]?.();\n}\n$$("nav button").forEach(b => b.onclick = () => showTab(b.dataset.tab));\nasync function refresh() { S = await api("state"); renderHeader(); return S; }\nfunction renderHeader() {\n  const e = S.engine || {}, c = $("#chipEngine");\n  c.classList.toggle("hidden", !!e.ready); c.onclick = () => showTab("classify"); c.style.cursor = "pointer";\n  const r = S.run, cr = $("#chipRun");\n  cr.classList.toggle("hidden", !r); if (r) { $("span:last-child", cr).textContent = r.name; cr.title = r.folder; }\n  const j = S.job, cj = $("#chipJob");\n  cj.classList.toggle("hidden", !(j && j.state === "running"));\n  if (j && j.state === "running") $("span:last-child", cj).textContent = `${j.title}: ${fmtN(j.done)} / ${fmtN(j.total)}`;\n}\n\nasync function busy(btn, fn) { const t = btn.innerHTML; btn.disabled = true; btn.innerHTML = "Working…"; try { await fn(); } catch (e) { err(e); } finally { btn.disabled = false; btn.innerHTML = t; } }\nasync function loadModelFile() {\n  const f = await pickFolder("Choose the folder that contains aru_noise_models.json", "", "bundle");\n  if (!f) return;\n  try { S = await api("load_models", {path: f}); renderHeader(); renderModels(); toast("Model file loaded"); } catch (e) { err(e); }\n}\nasync function useBuiltin() { try { S = await api("use_builtin"); renderHeader(); renderModels(); } catch (e) { err(e); } }\nfunction toggleAbout() { const c = $("#aboutCard"), h = c.classList.toggle("hidden"); $("#btnAbout").textContent = h ? "About the models" : "Hide details"; }\nfunction renderModels() {\n  const m = S.models, e = S.engine || {};\n  $("#modelErr").innerHTML = !e.ready ? note("err", "<b>The models could not be loaded.</b> " + e.problems.map(esc).join(" ") + " Use the button below to load a model file.") : "";\n  $("#modelLine").innerHTML = !m ? "No models loaded." : `<b style="color:var(--ink)">Models ready</b> · ordinal model and BRT ${m.source === "built-in" ? "built into the app" : "from your model file"}, fitted to ${fmtN(m.training.n_rows)} scored recordings · BRT threshold ${m.brt_threshold}`;\n  $("#modelInfo").innerHTML = S.models_error ? note("err", esc(S.models_error)) : !m ? "" : `\n    <p class="small muted" style="margin:0 0 8px">${m.note ? esc(m.note) : `Loaded from <span class="mono">${esc(m.source)}</span>`}</p>\n    <dl class="kv"><dt>Sound measurements</dt><dd>As in <code>03_covariate_prep.R</code> with Ruido 1.1.1: first 180 s of each WAV or FLAC; share of energy below 250 Hz; RMS of the left channel; background noise, soundscape power and entropy in 60-s bins (−90 dB floor) for the bird band (1–12 kHz) and the low band (&lt; 1 kHz), averaged over channels. Checked against R to within 1e-11.</dd>\n    <dt>Ordinal model</dt><dd class="mono">${esc(m.ord_location)}<br>nominal: ${esc(m.ord_nominal)}</dd>\n    <dt>Ordinal cut-offs</dt><dd>Bad if P(Bad) ≥ ${m.bad_cut}; otherwise Good if P(Good) ≥ ${m.good_cut}; otherwise Borderline</dd>\n    <dt>BRT</dt><dd>${fmtN(m.n_trees)} trees${m.depth ? `, depth ${m.depth}, shrinkage ${m.shrinkage}` : ""} · threshold ${m.brt_threshold} · withheld-test AUC ${m.test_auc ? (+m.test_auc).toFixed(3) : "–"}</dd>\n    <dt>Training data</dt><dd>${fmtN(m.training.n_rows)} scored recordings; withheld test set ${fmtN(m.training.n_brt_test)}</dd>\n    <dt>Exported</dt><dd>${esc(m.created)} · ${esc(m.r_version)} · ordinal ${esc(m.packages.ordinal)} · gbm ${esc(m.packages.gbm)} · fingerprint <span class="mono">${esc(m.fingerprint)}</span></dd></dl>`;\n  $("#btnBuiltin").classList.toggle("hidden", !m || m.source === "built-in");\n  if (!e.ready) { $("#aboutCard").classList.remove("hidden"); $("#btnAbout").textContent = "Hide details"; }\n}\n/* ---------- 2 classify ---------- */\nfunction defaultRunName() { const d = new Date(), z = n => String(n).padStart(2, "0"); return `quality_run_${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}`; }\nfunction newRunName(force) { if (force || !runNameTyped) { $("#runName").value = defaultRunName(); runNameTyped = false; checkOut(); } }\nlet classifyInit = false;\nfunction renderClassify() {\n  const st = S.settings || {};\n  if (!classifyInit) {\n    classifyInit = true;\n    if (st.input_folder) $("#inFolder").value = st.input_folder;\n    if (st.out_parent) $("#outParent").value = st.out_parent;\n    if (st.format) $$("input[name=fmt]").forEach(r => r.checked = r.value === st.format);\n    $("#workers").value = st.workers || Math.max(1, Math.min(8, (S.cpu || 2) - 1));\n    newRunName();\n  }\n  renderModels();\n  showJob(S.job);\n  checkOut();\n}\nasync function scan() {\n  const exts = [".wav"];\n  $("#scanInfo").innerHTML = `<p class="muted small">Looking for recordings…</p>`;\n  try {\n    const r = await api("scan", {folder: $("#inFolder").value, recursive: $("#recursive").checked, exts});\n    $("#scanInfo").innerHTML = r.n ? note("ok", `Found <b>${fmtN(r.n)}</b> recordings (${esc(r.size)}) in ${fmtN(r.n_dirs)} folder${r.n_dirs === 1 ? "" : "s"}: ` + Object.entries(r.by_ext).map(([k, v]) => `${fmtN(v)} ${esc(k)}`).join(", ") + ".")\n      : note("warn", "No WAV recordings were found here." + ($("#recursive").checked ? "" : " Try ticking “Include subfolders”."));\n    $("#selectBox").classList.toggle("hidden", !r.n);\n    selMode(); checkOut();\n  } catch (e) { $("#scanInfo").innerHTML = note("err", esc(e.message)); }\n}\nfunction selMode() { const some = $("input[name=selmode]:checked").value === "some"; $("#chooser").classList.toggle("hidden", !some); if (some) listFiles(); }\nlet fileOffset = 0;\nasync function listFiles(more) {\n  if (!more) fileOffset = 0;\n  const r = await api("scan_list", {filter: $("#fileFilter").value, offset: fileOffset, limit: 300});\n  const html = r.items.map(it => `<label><input type="checkbox" data-i="${it.i}" ${it.sel ? "checked" : ""}> ${esc(it.rel)}</label>`).join("");\n  if (more) $("#fileList").insertAdjacentHTML("beforeend", html); else $("#fileList").innerHTML = html;\n  $("#fileList .more")?.remove();\n  fileOffset += r.items.length;\n  if (fileOffset < r.matching) { $("#fileList").insertAdjacentHTML("beforeend", `<div class="more" style="padding:8px"><button class="b">Show more (${fmtN(r.matching - fileOffset)} left)</button></div>`); $("#fileList .more button").onclick = () => listFiles(true); }\n  $$("#fileList input").forEach(c => c.onchange = async () => { const s = await api("scan_select", {i: +c.dataset.i, value: c.checked}); $("#selCount").textContent = `${fmtN(s.selected)} of ${fmtN(s.n)} recordings selected`; });\n  $("#selCount").textContent = `${fmtN(r.selected)} of ${fmtN(r.n)} recordings selected · ${fmtN(r.matching)} shown by the filter`;\n}\nasync function selectShown(v) { await api("scan_select", {filter: $("#fileFilter").value, value: v}); listFiles(); }\nasync function checkOut() {\n  const parent = $("#outParent").value.trim(), name = $("#runName").value.trim(), box = $("#outCheck");\n  if (!parent) { box.innerHTML = ""; return; }\n  try {\n    const r = await api("check_folder", {path: parent, run_name: name});\n    let h = "";\n    if (!r.exists) h = note("warn", `This folder does not exist yet. <button class="ghost" onclick="makeOut()">Create it</button>`);\n    else if (!r.writable) h = note("err", "You do not have permission to save in this folder.");\n    else if (r.inside_input) h = note("warn", "This is inside your recordings folder. That is allowed (nothing is changed in it), but keeping results separate from raw recordings is safer.");\n    if (r.exists && r.run_is_ours) h += note("info", "A run with this name already exists here. Running again will <b>resume</b> it (only unfinished recordings are processed), or you can choose a new name.");\n    else if (r.exists && r.run_nonempty) h += note("warn", "A folder with this name exists and is not empty. Choose another name.");\n    else if (r.exists && r.writable) h += `<p class="small muted">Results will be saved in <span class="mono">${esc(r.target || "")}</span></p>`;\n    box.innerHTML = h;\n  } catch (e) { box.innerHTML = note("err", esc(e.message)); }\n}\nasync function makeOut() { try { await api("make_folder", {path: $("#outParent").value}); checkOut(); } catch (e) { if (e.message === "inside_input") { const ok = await dialog("Inside the recordings folder", "<p>The folder would be created inside your recordings folder. Continue?</p>", [{label: "Cancel"}, {label: "Create it", primary: true, value: 1}]); if (ok) { await api("make_folder", {path: $("#outParent").value, confirmed_inside: true}); checkOut(); } } else err(e); } }\nasync function startRun(extra = {}) {\n  const body = Object.assign({out_parent: $("#outParent").value, run_name: $("#runName").value, format: $("input[name=fmt]:checked").value,\n    workers: +$("#workers").value, only_selected: $("input[name=selmode]:checked")?.value === "some"}, extra);\n  if (!$("#outParent").value.trim()) return toast("Choose where to save the results first.");\n  try {\n    const r = await api("run_start", body);\n    if (r.need_confirm === "inside_input") { if (await dialog("Save inside the recordings folder?", "<p>The results folder would be inside your recordings folder. Your recordings will not be changed, but it is usually safer to keep results elsewhere.</p>", [{label: "Choose another place"}, {label: "Save there anyway", primary: true, value: 1}])) startRun(Object.assign(extra, {confirmed_inside: true})); return; }\n    if (r.need_confirm === "existing_run") { const v = await dialog("This run already exists", "<p>Resume it (keep earlier results and process only what is missing), or use a new folder name?</p>", [{label: "Cancel"}, {label: "Use a new name", value: "new"}, {label: "Resume", primary: true, value: "resume"}]); if (v === "resume") startRun(Object.assign(extra, {resume: true})); else if (v === "new") { $("#runName").value = $("#runName").value + "_2"; runNameTyped = true; checkOut(); } return; }\n    if (r.need_confirm === "nonempty") { dialog("Folder not empty", "<p>A folder with this name already exists and contains other files. Please choose a different run folder name.</p>"); return; }\n    $("#runDone").innerHTML = ""; showJob(r.job); startPolling();\n  } catch (e) { err(e); }\n}\nfunction showJob(j) {\n  const running = j && j.state === "running";\n  $("#btnRun").disabled = running; $("#btnCancel").classList.toggle("hidden", !running);\n  if (!j) return;\n  $("#runProgress").classList.remove("hidden");\n  const frac = j.total ? j.done / j.total : 0;\n  $("#pbar").style.width = (100 * frac).toFixed(1) + "%";\n  const phase = {metadata: "Reading file headers", models: "Measuring the recordings and running the models", index: "Finding recordings"}[j.phase] || "";\n  $("#ptext").innerHTML = `<b>${esc(j.title)}</b> · ${phase}${j.total ? `: ${fmtN(j.done)} / ${fmtN(j.total)}` : ""}${j.failed ? ` · <span style="color:var(--badink)">${fmtN(j.failed)} failed</span>` : ""}${j.warned ? ` · <span style="color:var(--warnink)">${fmtN(j.warned)} with warnings</span>` : ""}`;\n  $("#peta").textContent = j.state === "running" ? (j.eta != null ? "about " + dur(j.eta) + " left" : "") : ({done: "Finished", cancelled: "Cancelled", error: "Stopped with an error"}[j.state] || "");\n  $("#plog").textContent = j.lines.join("\\n");\n  if (j.state !== "running" && j.kind === "run") {\n    $("#runDone").innerHTML = j.state === "error" ? note("err", esc(j.error)) : note(j.state === "done" ? "ok" : "warn",\n      `${j.state === "done" ? "<b>Done.</b>" : "<b>Cancelled.</b> Results so far were saved; run again with the same name to resume."} ${j.result ? `Results file: <span class="mono">${esc(j.result.results_file)}</span>` : ""}\n      <div class="row" style="margin-top:8px"><button class="b p" onclick="showTab(\'results\')">See results</button><button class="b" onclick="api(\'open_folder\',{}).catch(err)">Open results folder</button></div>`);\n  }\n}\nfunction dur(s) { s = Math.round(s); if (s < 60) return s + " s"; if (s < 3600) return Math.round(s / 60) + " min"; return (s / 3600).toFixed(1) + " h"; }\nfunction startPolling() {\n  if (polling) return;\n  polling = setInterval(async () => {\n    try {\n      const r = await api("job"); S.job = r.job; S.run = r.run; renderHeader(); showJob(r.job);\n      if (!r.job || r.job.state !== "running") { clearInterval(polling); polling = null; await refresh(); newRunName(); }\n    } catch (e) { /* app closed */ }\n  }, 800);\n}\nasync function cancelJob() { if (await dialog("Cancel?", "<p>Stop the current task? Finished recordings are kept and the run can be resumed later.</p>", [{label: "Keep running"}, {label: "Cancel task", danger: true, value: 1}])) api("cancel"); }\n\n/* ---------- 3 results ---------- */\nconst CAT = {agree_good: "Good (both models)", agree_bad: "Bad (both models)", disagree: "Models disagree", failed: "Failed"};\nasync function loadResults() {\n  if (!S.run) { $("#resEmpty").innerHTML = note("info", "No results yet. <a href=\'#\' onclick=\\"showTab(\'classify\');return false\\">Classify recordings</a>, or <a href=\'#\' onclick=\'openRun();return false\'>open a previous run</a>."); $("#resBody").classList.add("hidden"); return; }\n  $("#resEmpty").innerHTML = ""; $("#resBody").classList.remove("hidden");\n  let r; try { r = await api("results"); } catch (e) { return err(e); }\n  const run = r.run, c = run.counts, ru = run.rules;\n  $("#resName").textContent = run.name;\n  $("#resFile").textContent = run.results_path || run.results_file;\n  $("#resRules").innerHTML = `Rules in this file: BRT threshold <b>${ru.brt_threshold}</b> · ordinal cut-offs Good ≥ ${ru.ord_good_cut}, Bad ≥ ${ru.ord_bad_cut} · ordinal Borderline ${({not_good: "counts as Bad", good: "counts as Good", review: "is flagged as a disagreement"})[ru.borderline_rule]} · <a href="#" onclick="showTab(\'threshold\');return false">Change the threshold and re-classify</a>`;\n  let w = "";\n  if (run.engine.mode !== "python") w += note("warn", "This run was made with an earlier test version of the app (placeholder covariates). Classify again for real results.");\n  if (c.attention) w += note("warn", `<b>${fmtN(c.attention)} recording${c.attention === 1 ? "" : "s"} need${c.attention === 1 ? "s" : ""} attention</b> (e.g. not 16-bit audio, shorter than 3 minutes, or covariates outside the training range). Their classifications are less reliable. <a href="#" onclick="setCat(\'attention\');return false">Show them</a>.`);\n  if (run.write_error) w += note("err", esc(run.write_error));\n  if (run.integrity) w += run.integrity.n_changed ? note("err", `${fmtN(run.integrity.n_changed)} recordings changed on disk during the run (not by this app). See run_info.json.`) : "";\n  $("#resWarn").innerHTML = w;\n  const tile = (v, l, sw, cat) => `<div class="tile ${cat ? "click" : ""}" ${cat ? `onclick="setCat(\'${cat}\')"` : ""}><div class="v">${fmtN(v)}</div><div class="l">${sw ? `<i class="sw" style="background:${sw}"></i>` : ""}${l}</div></div>`;\n  $("#tiles").innerHTML = tile(run.n, "Recordings", null, "all") + tile(c.agree_good, "Good (both models)", "var(--good)", "agree_good") + tile(c.agree_bad, "Bad (both models)", "var(--bad)", "agree_bad")\n    + tile(c.disagree, `Models disagree${c.disagree ? ` · ${fmtN(c.disagree_open || 0)} not validated` : ""}`, "var(--warn)", "disagree") + tile(c.validated, "Validated by you", "var(--acc)", "validated") + tile(c.attention, "Need attention", "var(--warn)", "attention") + tile(c.failed, "Failed to process", "var(--ink3)", "failed");\n  histogram($("#histChart"), r.hist, ru.brt_threshold);\n  const dl = Object.entries(r.disagreements);\n  $("#disList").innerHTML = dl.length ? "<b>Types of disagreement:</b> " + dl.map(([k, v]) => `${esc(k)}: ${fmtN(v)}`).join(" · ") : "";\n  loadTable(0);\n}\nfunction setCat(c) { $$("input[name=cat]").forEach(r => r.checked = r.value === c); loadTable(0); $("#resTable").scrollIntoView({behavior: "smooth", block: "center"}); }\n$$("input[name=cat]").forEach(r => r.onchange = () => loadTable(0));\nlet tblOff = 0;\nasync function loadTable(off) {\n  tblOff = off;\n  const r = await api("results_table", {category: $("input[name=cat]:checked").value, search: $("#resSearch").value, offset: off, limit: 100});\n  $("#resTable").innerHTML = `<tr><th>File</th><th>Folder</th><th>Date / time</th><th>Ordinal</th><th>BRT P(Good)</th><th>BRT</th><th>Final class</th><th>Based on</th></tr>` +\n    (r.rows.length ? r.rows.map(x => `<tr class="click" onclick="openItem(${x.id})"><td class="mono">${esc(x.file_name)}</td><td class="small muted">${esc(x.folder)}</td><td class="small">${esc(x.datetime)}</td>\n    <td>${badge(x.ord_class)}</td><td class="mono">${x.brt_p == null ? "" : (+x.brt_p).toFixed(3)}</td><td>${badge(x.brt_class)}</td><td>${badge(x.final)}${x.category === "failed" ? `<span class="badge failed">failed</span>` : ""}</td><td class="small muted">${esc(x.label ? "Your label: " + x.label : x.source)}${x.error ? `<div style="color:var(--badink)">${esc(x.error)}</div>` : ""}${warnTags(x.warnings)}</td></tr>`).join("")\n    : `<tr><td colspan="8" class="muted">No recordings in this view.</td></tr>`);\n  const pages = Math.ceil(r.total / 100), pg = off / 100;\n  $("#resPager").innerHTML = pages > 1 ? `<button class="b" ${pg ? "" : "disabled"} onclick="loadTable(${off - 100})">← Previous</button><span class="small muted">Page ${pg + 1} of ${pages} · ${fmtN(r.total)} recordings</span><button class="b" ${pg + 1 < pages ? "" : "disabled"} onclick="loadTable(${off + 100})">Next →</button>` : `<span class="small muted">${fmtN(r.total)} recordings</span>`;\n}\nfunction warnTags(w) {\n  if (!w) return "";\n  const t = [];\n  if (/bit|float/.test(w)) t.push("not 16-bit");\n  if (/long \\(training/.test(w)) t.push("under 3 min");\n  if (/outside the training range/.test(w)) t.push("outside training range");\n  return `<div style="margin-top:3px" title="${esc(w)}">${t.map(s => `<span class="wtag">⚠ ${s}</span>`).join(" ")}</div>`;\n}\nasync function openItem(id) {\n  let it; try { it = await api("item", {id}); } catch (e) { return err(e); }\n  const p = dialog(it.file_name, `<div id="itemBox"></div>`, [{label: "Close", primary: true}], true);\n  const holder = $("#itemBox", dialog.last); holder.appendChild(cardEl(it, null, false)); await p; stopAll();\n  if (curTab === "results") loadResults(); if (curTab === "threshold") loadThreshold();\n}\nasync function openRun() {\n  const f = await pickFolder("Open a previous run (its results folder)", S.run ? S.run.folder : (S.settings || {}).out_parent, "run");\n  if (!f) return;\n  try { await api("open_run", {folder: f}); await refresh(); showTab(curTab); toast("Opened " + S.run.name); } catch (e) { err(e); }\n}\n\n/* ---------- 4 validate ---------- */\nlet VAL = {items: [], page: 0, round: null, fields: []}, PER = 6;\nasync function loadValidate() {\n  if (!S.run) { $("#valEmpty").innerHTML = note("info", "Classify recordings first (or open a previous run) to validate them."); $("#valBody").classList.add("hidden"); return; }\n  $("#valEmpty").innerHTML = ""; $("#valBody").classList.remove("hidden");\n  $("#validator").value = (S.settings || {}).validator || "";\n  const sp = (S.settings || {}).spec || {}; if (sp.fmax) $("#fmax").value = sp.fmax; if (sp.mode) $("#contrast").value = sp.mode;\n  await loadFields();\n  await loadRounds();\n  if (!(S.settings || {}).guide_seen && VAL.items.length) { api("prefs", {guide_seen: true}).catch(() => {}); S.settings.guide_seen = true; showGuide(false); }\n}\nlet chosenPool = "disagree", chosenFields = [];\nasync function loadFields() {\n  const r = await api("fields", {pool: chosenPool});\n  VAL.fields = r.fields;\n  $("#poolOpts").innerHTML = Object.entries(r.pools).map(([k, p]) => `<label class="opt"><input type="radio" name="pool" value="${k}" ${k === chosenPool ? "checked" : ""}><div><div class="t1">${esc(p.label)}</div><div class="t2">${({disagree: "Settles the recordings the models could not agree on.", accepted: "Your clean set: checks how many Bad ones slipped in.", bad_both: "Set aside as Bad: checks how many usable ones are lost.", brt_good: "Everything the BRT accepts: best for choosing a threshold.", all: "Every recording that was processed."})[k]}</div></div><span class="cnt">${fmtN(p.n)}</span></label>`).join("");\n  $$("input[name=pool]").forEach(x => x.onchange = () => { chosenPool = x.value; loadFields(); });\n  chosenFields = chosenFields.filter(k => r.fields.some(f => f.key === k));\n  const fld = f => `<label class="chk" style="align-items:center"><input type="checkbox" class="fld" value="${f.key}" ${chosenFields.includes(f.key) ? "checked" : ""}>\n    <span><b>${esc(f.label)}</b> <span class="muted small">· ${fmtN(f.n_pool_groups)} group${f.n_pool_groups === 1 ? "" : "s"}, e.g. ${f.examples.slice(0, 2).map(esc).join(", ")}</span></span>\n    ${f.folder ? `<button class="ghost small" title="Give this folder level a name, e.g. Site" onclick="event.preventDefault();nameLevel(\'${f.key}\')">✎ name</button>` : ""}</label>`;\n  const main = r.fields.filter(f => !f.more || chosenFields.includes(f.key)), more = r.fields.filter(f => f.more && !chosenFields.includes(f.key));\n  $("#fieldOpts").innerHTML = r.fields.length ? main.map(fld).join("") + (more.length ? `<details class="ex"><summary>More ways to group (${more.length})</summary><div style="background:none;padding:0 0 0 4px">${more.map(fld).join("")}</div></details>` : "") : `<p class="muted small">No recorder details or folders found to group by.</p>`;\n  $$(".fld").forEach(x => x.onchange = () => { chosenFields = $$(".fld").filter(c => c.checked).map(c => c.value); if (chosenFields.length > 4) { x.checked = false; chosenFields.pop(); toast("Up to 4 groupings"); } preview(); });\n  $("#exampleFolder").innerHTML = r.example_folder ? `Example folder: <span class="mono">${esc(r.example_folder)}</span>. Folder levels are read from where your recordings are stored, so you can group by site if your folders are organised by site.` : "";\n  preview();\n}\nasync function nameLevel(key) {\n  const f = VAL.fields.find(x => x.key === key);\n  const v = await dialog("Name this folder level", `<p>${esc(f.default_label)} — e.g. ${f.examples.map(esc).join(", ")}</p><p>What does this level represent? (e.g. Site, Station, PSU). The name is used here and as a column in the results file.</p><input type="text" id="lvlName" value="${esc(f.custom ? f.label : "")}" style="width:100%" maxlength="40">`,\n    [{label: "Cancel"}, {label: "Save", primary: true, collect: sc => ({name: $("#lvlName", sc).value})}]);\n  if (v) { await api("name_level", {key, name: v.name}).catch(err); loadFields(); }\n}\nlet PSEED = 1 + Math.floor(Math.random() * 999998);\nfunction sampleBody() { return {pool: chosenPool, fields: chosenFields, n: +$("#nSample").value, allocation: $("input[name=alloc]:checked").value, at_least_one: $("#atLeastOne").checked, seed: +$("#seed").value || PSEED}; }\nasync function preview() {\n  try {\n    const r = await api("sample_preview", sampleBody());\n    if (!r.pool_size) { $("#previewBox").innerHTML = note("info", "There are no recordings left to check in this group."); return; }\n    const rows = r.rows.map(x => `<tr><td>${esc(x.stratum)}</td><td style="text-align:right">${fmtN(x.available)}</td><td style="text-align:right;font-weight:${x.sample ? 700 : 400}">${fmtN(x.sample)}</td></tr>`).join("");\n    $("#previewBox").innerHTML = `<div class="small"><b>${fmtN(r.total)}</b> recordings will be picked at random${r.n_strata > 1 ? ` from ${fmtN(r.n_strata)} groups` : ""} (out of ${fmtN(r.pool_size)})${r.total < +$("#nSample").value ? ", fewer than asked because the group is smaller" : ""}.${r.total < r.n_strata ? " There are more groups than recordings, so some groups get none." : ""}\n      ${r.n_strata > 1 ? `<button class="linkb" onclick="$(\'#prevTbl\').classList.toggle(\'hidden\')">Show per group</button>` : ""}</div>\n      <div class="tbl-wrap hidden" id="prevTbl" style="max-height:200px;margin-top:6px"><table class="t"><tr><th>Group</th><th style="text-align:right">Available</th><th style="text-align:right">Picked</th></tr>${rows}</table></div>`;\n  } catch (e) { $("#previewBox").innerHTML = note("err", esc(e.message)); }\n}\nasync function draw() {\n  try { const r = await api("sample_draw", sampleBody()); PSEED = 1 + Math.floor(Math.random() * 999998); toast(`Batch ${r.round}: ${r.n} recordings ready to label`); VAL.round = r.round; await loadRounds(r.round); loadFields(); $("#reviewCard").scrollIntoView({behavior: "smooth"}); } catch (e) { err(e); }\n}\nasync function loadRounds(sel) {\n  const r = await api("rounds");\n  $("#reviewCard").classList.toggle("hidden", !r.rounds.length);\n  if (!r.rounds.length) return;\n  const cur = sel || VAL.round || r.rounds[r.rounds.length - 1].round;\n  $("#roundSel").innerHTML = r.rounds.map(x => `<option value="${x.round}" ${x.round === cur ? "selected" : ""}>Batch ${x.round} · ${esc(x.pool_label)} · ${x.labelled}/${x.n} labelled</option>`).join("");\n  await loadRound();\n}\nasync function loadRound() {\n  const k = +$("#roundSel").value; VAL.round = k;\n  const r = await api("round_items", {round: k}); VAL.items = r.items;\n  const firstOpen = VAL.items.findIndex(x => !x.label);\n  VAL.page = firstOpen < 0 ? 0 : Math.floor(firstOpen / PER);\n  renderCards();\n}\nfunction vProgress() {\n  const n = VAL.items.length, d = VAL.items.filter(x => x.label).length;\n  $("#vbar").style.width = (n ? 100 * d / n : 0) + "%"; $("#vcount").textContent = `${d} of ${n} labelled`;\n  const o = $("#roundSel").selectedOptions[0]; if (o) o.textContent = o.textContent.replace(/\\d+\\/\\d+ labelled/, `${d}/${n} labelled`);\n}\nfunction renderCards() {\n  stopAll();\n  const box = $("#cards"); box.innerHTML = "";\n  const pages = Math.ceil(VAL.items.length / PER);\n  VAL.items.slice(VAL.page * PER, VAL.page * PER + PER).forEach(it => box.appendChild(cardEl(it, VAL.round, $("#blind").checked)));\n  $("#vPager").innerHTML = pages > 1 ? `<button class="b" ${VAL.page ? "" : "disabled"} onclick="VAL.page--;renderCards();window.scrollTo({top:$(\'#reviewCard\').offsetTop-120,behavior:\'smooth\'})">← Previous</button><span class="small muted">Page ${VAL.page + 1} of ${pages}</span><button class="b" ${VAL.page + 1 < pages ? "" : "disabled"} onclick="VAL.page++;renderCards();window.scrollTo({top:$(\'#reviewCard\').offsetTop-120,behavior:\'smooth\'})">Next →</button>` : "";\n  vProgress();\n  $("#vDoneRow").classList.toggle("hidden", VAL.page + 1 < pages);\n  $("#vWarn").innerHTML = S.run && S.run.write_error ? note("err", esc(S.run.write_error)) : "";\n}\nfunction specURL(it) {\n  const fm = $("#fmax").value, mode = $("#contrast").value;\n  return `/api/spec?t=${T}&id=${it.id}&w=900&h=220&fmax=${fm}&mode=${mode}`;\n}\nfunction specPrefs() { api("prefs", {spec: {fmax: $("#fmax").value, mode: $("#contrast").value}}).catch(() => {}); renderCards(); }\nfunction stopAll() { $$("audio").forEach(a => { a.pause(); }); }\nfunction cardEl(it, round, blind) {\n  const el = document.createElement("div"); el.className = "vcard" + (it.label ? " done" : "");\n  const fmaxSel = ($("#fmax") || {}).value || "12000";\n  const nyq = (it.sample_rate || 0) / 2 || 12000;\n  const fmax = fmaxSel === "full" ? nyq : Math.min(+fmaxSel, nyq);\n  const step = fmax <= 4000 ? 1000 : fmax <= 12000 ? 2000 : fmax <= 24000 ? 4000 : 10000;\n  let yl = ""; for (let f = 0; f <= fmax + 1; f += step) yl += `<div class="yl" style="bottom:${100 * f / fmax}%">${f / 1000}k</div>`;\n  const D = +it.duration || 0;\n  const tstep = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find(s => D / s <= 8) || 900;\n  let xl = ""; for (let t = 0; t <= D + 1e-6 && D; t += tstep) xl += `<div class="xl" style="left:${100 * t / D}%">${t >= 60 ? Math.floor(t / 60) + ":" + String(Math.round(t % 60)).padStart(2, "0") : t + "s"}</div>`;\n  const opts = ["Good", "Bad"];\n  const pretty = {Good: "Good", Bad: "Bad"};\n  const meta = [it.stratum ? "Group: " + it.stratum : "", it.datetime, it.aru_model ? it.aru_model + (it.aru_serial ? " " + it.aru_serial : "") : "", D ? dur(D) : ""].filter(Boolean).map(esc).join(" · ");\n  el.innerHTML = `<div class="hd"><span class="fn">${esc(it.file_name)}</span>${it.label ? `<span class="right">${badge(it.label)}</span>` : ""}</div>\n    <div class="meta">${meta}${it.folder && it.folder !== "." ? `<br><span class="mono" style="font-size:11.5px">${esc(it.folder)}</span>` : ""}</div>\n    <div class="spec"><div class="load">Drawing spectrogram…</div><img alt="Spectrogram of ${esc(it.file_name)}" loading="lazy">${yl}${xl}<div class="ph"></div></div>\n    <div class="player"><button title="Play / pause">▶</button><span class="tm">0:00 / ${D ? fmtT(D) : "–"}</span></div>\n    <div class="lbtns">${opts.map(o => `<button class="${o} ${it.label === o ? "on" : ""}" data-l="${o}">${pretty[o]}</button>`).join("")}</div>\n    ${blind ? "" : `<div class="pred">Ordinal: ${badge(it.ord_class)} <span class="mono">(G ${(+it.ord_p[0]).toFixed(2)} · B ${(+it.ord_p[1]).toFixed(2)} · Bad ${(+it.ord_p[2]).toFixed(2)})</span> · BRT: ${badge(it.brt_class)} <span class="mono">P(Good) ${(+it.brt_p).toFixed(3)}</span></div>`}`;\n  const img = $("img", el);\n  img.onload = () => $(".load", el)?.remove(); img.onerror = () => { $(".load", el).textContent = "Could not draw this recording."; };\n  img.src = specURL(it);\n  const audio = makePlayer(el, `/api/audio?t=${T}&id=${it.id}`, `/api/audio?t=${T}&id=${it.id}&convert=1`, D);\n  $$(".lbtns button", el).forEach(b => b.onclick = async () => {\n    const lab = it.label === b.dataset.l ? "" : b.dataset.l;\n    audio.pause();\n    try {\n      const r = await api("label", {id: it.id, label: lab, validator: ($("#validator") || {}).value || "", round});\n      Object.assign(it, r.item); S.run = r.run;\n      el.classList.toggle("done", !!it.label);\n      $$(".lbtns button", el).forEach(x => x.classList.toggle("on", x.dataset.l === it.label));\n      const hd = $(".hd", el); $(".right", hd)?.remove(); if (it.label) hd.insertAdjacentHTML("beforeend", `<span class="right">${badge(it.label)}</span>`);\n      if (round != null) vProgress();\n    } catch (e) { err(e); }\n  });\n  return el;\n}\nfunction fmtT(s) { s = Math.max(0, s || 0); const m = Math.floor(s / 60); return m + ":" + String(Math.floor(s % 60)).padStart(2, "0"); }\n\n/* ---------- 5 threshold ---------- */\n/* ---------- charts (SVG) ---------- */\nconst NS = "http://www.w3.org/2000/svg";\nfunction svgEl(w, h) { return `<svg viewBox="0 0 ${w} ${h}" role="img">`; }\nfunction tipOn(box, html, x, y) { let t = $(".tip", box); if (!t) { t = document.createElement("div"); t.className = "tip"; box.appendChild(t); } t.innerHTML = html; t.style.display = "block"; const bw = box.clientWidth; t.style.left = Math.min(Math.max(0, x + 12), bw - t.offsetWidth - 4) + "px"; t.style.top = (y - t.offsetHeight - 10) + "px"; }\nfunction tipOff(box) { const t = $(".tip", box); if (t) t.style.display = "none"; }\nfunction axisX(W, H, m, ticks, fmt) { return ticks.map(v => { const x = m.l + v * (W - m.l - m.r); return `<line x1="${x}" x2="${x}" y1="${H - m.b}" y2="${H - m.b + 4}" stroke="var(--axis)"/><text x="${x}" y="${H - m.b + 16}" text-anchor="middle">${fmt(v)}</text>`; }).join(""); }\nfunction histogram(box, bins, thr) {\n  const W = 980, H = 260, m = {l: 48, r: 12, t: 10, b: 40}, iw = W - m.l - m.r, ih = H - m.t - m.b;\n  const tot = bins.map(b => b.Good + b.Borderline + b.Bad), mx = Math.max(1, ...tot);\n  const nice = niceMax(mx), y = v => m.t + ih - v / nice * ih, bw = iw / bins.length;\n  let s = svgEl(W, H);\n  niceTicks(nice).forEach(v => s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${fmtN(v)}</text>`);\n  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}" stroke="var(--axis)"/>`;\n  bins.forEach((b, i) => {\n    let acc = 0; const x = m.l + i * bw + 1.5, w = bw - 3;\n    [["Good", "var(--good)"], ["Borderline", "var(--warn)"], ["Bad", "var(--bad)"]].forEach(([k, col], j, arr) => {\n      if (!b[k]) return; const y0 = y(acc), y1 = y(acc + b[k]); acc += b[k];\n      const top = acc === tot[i];\n      const hgt = Math.max(0, y0 - y1 - (top ? 0 : 2));\n      s += top && hgt > 4 ? `<path d="M${x},${y0}V${y1 + 4}q0,-4 4,-4h${w - 8}q4,0 4,4V${y0}Z" fill="${col}"/>` : `<rect x="${x}" y="${y1 + (top ? 0 : 2)}" width="${w}" height="${hgt}" fill="${col}"/>`;\n    });\n    s += `<rect class="hit" data-i="${i}" x="${m.l + i * bw}" y="${m.t}" width="${bw}" height="${ih}" fill="transparent"/>`;\n  });\n  const tx = m.l + thr * iw;\n  s += `<line x1="${tx}" x2="${tx}" y1="${m.t - 4}" y2="${H - m.b}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${tx + 5}" y="${m.t + 8}" style="fill:var(--ink)">threshold ${thr}</text>`;\n  s += axisX(W, H, m, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1], v => v.toFixed(1));\n  s += `<text x="${m.l + iw / 2}" y="${H - 4}" text-anchor="middle">BRT probability that the recording is Good</text><text transform="rotate(-90)" x="${-(m.t + ih / 2)}" y="12" text-anchor="middle">Recordings</text></svg>`;\n  box.innerHTML = s;\n  $$(".hit", box).forEach(r => { r.onmousemove = e => { const b = bins[+r.dataset.i], br = box.getBoundingClientRect(); tipOn(box, `<b>P(Good) ${b.lo.toFixed(2)}–${b.hi.toFixed(2)}</b><br>Ordinal Good: ${fmtN(b.Good)}<br>Ordinal Borderline: ${fmtN(b.Borderline)}<br>Ordinal Bad: ${fmtN(b.Bad)}`, e.clientX - br.left, e.clientY - br.top); }; r.onmouseleave = () => tipOff(box); });\n}\nfunction niceMax(v) { const p = Math.pow(10, Math.floor(Math.log10(v))); for (const k of [1, 2, 2.5, 5, 10]) if (k * p >= v) return k * p; return 10 * p; }\nfunction niceTicks(mx) { const st = mx / 4; return [0, st, 2 * st, 3 * st, mx].map(v => Math.round(v * 100) / 100); }\n/* ---------- short help behind "?" buttons ---------- */\nconst HELP = {\n  wavonly: "The R protocol reads WAV files with <code>tuneR::readWave</code>. FLAC is lossless compression of the same samples, so a FLAC file gives exactly the same measurements as the WAV it was made from. Lossy formats such as MP3 change the sound and are skipped.",\n  format: "<b>CSV</b> opens in R, Python, Excel and LibreOffice and is the safest for analysis. <b>Excel</b> adds sheets with run details and the validation log, but is slower for very large runs.",\n  workers: "Workers measure several recordings at the same time (about 2 seconds per 3-minute recording each). More workers finish sooner but use more memory, roughly 0.5 GB each. The default leaves one processor core free so the computer stays responsive.",\n  hist: "Each bar counts recordings by the BRT\'s probability that the recording is Good, coloured by what the ordinal model said. Recordings right of the dashed line are Good for the BRT. Green on the left and red on the right are where the two models disagree.",\n  strata: "Picks recordings separately within each group, for example each site or recorder, so every group is represented and the sample is not dominated by the largest ones. Leave everything unticked for a simple random sample.",\n  seed: "The sample is random. Its seed (a number) is stored in run_info.json, so the same sample can be drawn again by entering that number here.",\n  blind: "Seeing what the models said tends to pull your judgement towards them, which would make the models look better than they are. Labelling without seeing them keeps your check independent.",\n  contrast: "<b>Same scale for all</b>: loud recordings look brighter than quiet ones, so noise levels can be compared between recordings. <b>Adjust to each recording</b> stretches the colours of each one, which helps to see faint sounds in quiet recordings.",\n  spec: "Time runs left to right and pitch runs bottom to top. Colour shows loudness, from dark blue (quiet) through green to yellow (loud). Bird song appears as short bright strokes, usually between 1 and 10 kHz. Wind and handling noise show as a bright band along the bottom, rain as vertical speckles across all pitches, and insects or frogs as long horizontal bands.",\n  threshold: "The BRT calls a recording Good when its probability of Good is at or above this value. A higher threshold lets fewer Bad recordings through, but also sets aside more Good ones.",\n  apply: "The models do not need to measure the recordings again: each recording\'s BRT probability is already saved, so a new threshold only changes which side of the line each one falls. A new results file is written next to the current one (for example <i>classifications_brt-0.850.csv</i>), your labels are carried over, and later labels go into the new file.",\n  target: "The clean rate your BRT script aimed for when it chose its threshold (98% means at most 2% of accepted recordings are Bad). The suggested threshold is the one that keeps the most Good recordings while meeting this rate on your labels.",\n  clean: "Of the labelled recordings the BRT would accept as Good at this threshold, the share you said were Good. Higher is better.",\n  kept: "Of the recordings you said were Good, the share the BRT would accept at this threshold. Higher is better."\n};\nfunction initHelp() {\n  const pop = $("#pop"); let owner = null;\n  const close = () => { pop.classList.add("hidden"); owner?.classList.remove("on"); owner = null; };\n  document.addEventListener("click", e => {\n    const b = e.target.closest(".qm");\n    if (!b) { if (!e.target.closest("#pop")) close(); return; }\n    e.preventDefault(); e.stopPropagation();\n    if (owner === b) return close();\n    close(); owner = b; b.classList.add("on");\n    pop.innerHTML = HELP[b.dataset.h] || ""; pop.classList.remove("hidden");\n    const r = b.getBoundingClientRect(), w = pop.offsetWidth;\n    pop.style.left = Math.max(8, Math.min(window.scrollX + r.left - 20, window.scrollX + document.documentElement.clientWidth - w - 12)) + "px";\n    pop.style.top = (window.scrollY + r.bottom + 8) + "px";\n  }, true);\n  document.addEventListener("keydown", e => { if (e.key === "Escape") close(); });\n  window.addEventListener("scroll", close, {passive: true});\n}\n\n/* ---------- audio player shared by recordings and examples ---------- */\nfunction makePlayer(el, src, fallback, D) {\n  const spec = $(".spec", el), ph = $(".ph", el), btn = $(".player button", el), tm = $(".tm", el);\n  const audio = new Audio(); audio.preload = "none"; let converted = false;\n  audio.src = src;\n  audio.onerror = () => { if (fallback && !converted) { converted = true; audio.src = fallback; audio.play().catch(() => {}); } else toast("This recording could not be played."); };\n  el.appendChild(audio); audio.style.display = "none";\n  let raf;\n  const tick = () => { const d = audio.duration || D; if (d) { ph.style.left = (100 * audio.currentTime / d) + "%"; tm.textContent = `${fmtT(audio.currentTime)} / ${fmtT(d)}`; } if (!audio.paused) raf = requestAnimationFrame(tick); };\n  audio.onplay = () => { $$("audio").forEach(a => a !== audio && a.pause()); btn.textContent = "❚❚"; ph.style.display = "block"; tick(); };\n  audio.onpause = () => { btn.textContent = "▶"; cancelAnimationFrame(raf); };\n  audio.onended = () => { btn.textContent = "▶"; };\n  btn.onclick = () => audio.paused ? audio.play().catch(e => toast("Playback failed: " + e.message)) : audio.pause();\n  spec.onclick = e => { const r = spec.getBoundingClientRect(); const f = (e.clientX - r.left) / r.width; const go = () => { audio.currentTime = f * (audio.duration || D); audio.play().catch(() => {}); }; if (audio.readyState >= 1) go(); else { audio.addEventListener("loadedmetadata", go, {once: true}); audio.load(); } };\n  return audio;\n}\nfunction axisLabels(fmax, D) {\n  const step = fmax <= 4000 ? 1000 : fmax <= 12000 ? 2000 : fmax <= 24000 ? 4000 : 10000;\n  let yl = ""; for (let f = 0; f <= fmax + 1; f += step) yl += `<div class="yl" style="bottom:${100 * f / fmax}%">${f / 1000}k</div>`;\n  const tstep = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find(s => D / s <= 8) || 900;\n  let xl = ""; for (let t = 0; t <= D + 1e-6 && D; t += tstep) xl += `<div class="xl" style="left:${100 * t / D}%">${t >= 60 ? Math.floor(t / 60) + ":" + String(Math.round(t % 60)).padStart(2, "0") : t + "s"}</div>`;\n  return yl + xl;\n}\n\n/* ---------- Good / Bad guide with example recordings ---------- */\nconst GUIDE = `<div class="guide">\n  <p style="margin-top:0">Judge the <b>whole recording</b> (listen, or scan the spectrogram) and ask: <i>could someone detect and identify the birds that were singing, for most of this recording?</i></p>\n  <div class="grid2" style="gap:14px">\n    <div><b style="color:var(--goodink)">Good</b>\n      <ul style="margin:4px 0 0;padding-left:18px">\n        <li>Background is quiet, or a steady low hum that does not cover bird sounds.</li>\n        <li>Bird calls and songs (if any) stand out clearly: crisp bright marks on a dark background.</li>\n        <li>Brief interruptions are fine: a single gust, a passing vehicle, a few raindrops, a short handling noise.</li>\n        <li>A quiet recording with no birds can still be Good: what matters is whether birds <i>would</i> have been heard.</li>\n      </ul></div>\n    <div><b style="color:var(--badink)">Bad</b>\n      <ul style="margin:4px 0 0;padding-left:18px">\n        <li>Noise covers, or would cover, bird sounds for a large part of the recording:</li>\n        <li><b>wind</b>: rumbling or buffeting; a bright band along the bottom, often in gusts;</li>\n        <li><b>rain</b>: crackle or patter; vertical speckles across all pitches;</li>\n        <li><b>traffic, engines, machinery</b>, or <b>loud insects or frogs</b> covering much of the 1–10 kHz bird range;</li>\n        <li><b>equipment problems</b>: distortion, static, crackle, dropouts, or near-silence from a faulty microphone.</li>\n      </ul></div>\n  </div>\n  <p style="margin:10px 0 0"><b>In doubt, choose Bad.</b> When the BRT was trained, borderline recordings were grouped with the bad ones, so Good means clearly usable.</p>\n  <h4 id="exHead" style="margin:18px 0 4px;font-size:15px">Examples</h4><div id="exBox"><p class="small muted">Loading…</p></div>\n</div>`;\nasync function showGuide(toExamples) {\n  const p = dialog("What counts as Good or Bad?", GUIDE, [{label: "Close", primary: true}], true);\n  const sc = dialog.last, box = $("#exBox", sc);\n  try {\n    const r = await api("examples");\n    if (!r.examples.length) box.innerHTML = note("info", "No example recordings have been added to this copy of the app yet.");\n    else { box.innerHTML = `<div class="exgrid"></div>`; r.examples.forEach(ex => $(".exgrid", box).appendChild(exCard(ex))); }\n  } catch (e) { box.innerHTML = note("err", esc(e.message)); }\n  if (toExamples) $("#exHead", sc).scrollIntoView({block: "start"});\n  await p; stopAll();\n}\nfunction exCard(ex) {\n  const el = document.createElement("div"); el.className = "vcard";\n  el.innerHTML = `<div class="hd">${badge(ex.label)}<span class="small muted" style="margin-left:6px">${esc(ex.caption)}</span></div>\n    <div class="spec"><img alt="Spectrogram of a ${esc(ex.label)} example" src="/api/example?t=${T}&i=${ex.i}&kind=png">${axisLabels(ex.fmax, ex.duration)}<div class="ph"></div></div>\n    <div class="player"><button title="Play / pause">▶</button><span class="tm">0:00 / ${fmtT(ex.duration)}</span></div>`;\n  makePlayer(el, `/api/example?t=${T}&i=${ex.i}&kind=audio`, null, ex.duration);\n  return el;\n}\n\n/* ---------- Done / Quit ---------- */\nasync function doneValidating() {\n  stopAll();\n  let r; try { r = await api("save_now", {round: VAL.round}); } catch (e) { return err(e); }\n  const open = r.round_open ? `<p>${fmtN(r.round_open)} recording${r.round_open === 1 ? " is" : "s are"} not labelled yet in this batch. You can come back to ${r.round_open === 1 ? "it" : "them"} at any time.</p>` : "";\n  const v = await dialog("Labels saved", `<p>The results file now includes your <b>${fmtN(r.n_labels)}</b> label${r.n_labels === 1 ? "" : "s"} (column <i>class_source</i> = Manual validation):</p><p class="mono small" style="word-break:break-all">${esc(r.path)}</p>${open}`,\n    [{label: "Open results folder", value: "folder"}, {label: "Close"}, {label: "Check the threshold", primary: true, value: "thr"}]);\n  if (v === "folder") api("open_folder", {}).catch(err);\n  if (v === "thr") showTab("threshold");\n}\nfunction stopped() {\n  document.body.innerHTML = `<div style="max-width:560px;margin:90px auto;padding:0 24px;line-height:1.55"><h2 style="margin:0 0 8px">The app has stopped</h2><p>Your results and labels are saved. You can close this browser tab.</p><p class="muted">To start again, open <b>ARU Noise Classifier</b> from your app menu, Start menu or Applications folder.</p></div>`;\n}\nasync function quitApp() {\n  if (!await dialog("Quit the app?", "<p>Your results and labels are saved first. You can start the app again at any time.</p>", [{label: "Cancel"}, {label: "Quit", primary: true, value: 1}])) return;\n  try {\n    let r = await api("quit");\n    if (r.need_confirm === "job") {\n      if (!await dialog("A task is still running", "<p>Stop it and quit? Finished recordings are kept, and the run can be resumed later with the same folder name.</p>", [{label: "Keep running"}, {label: "Stop and quit", danger: true, value: 1}])) return;\n      r = await api("quit", {force: true});\n    }\n  } catch (e) { return err(e); }\n  stopped();\n}\n\n/* ---------- threshold tab ---------- */\nlet TH = null;\nconst clampT = v => Math.min(0.995, Math.max(0.01, +v));\nasync function loadThreshold() {\n  if (!S.run) { $("#thrEmpty").innerHTML = note("info", "Classify recordings first (or open a previous run)."); $("#thrBody").classList.add("hidden"); return; }\n  $("#thrEmpty").innerHTML = ""; $("#thrBody").classList.remove("hidden");\n  const ru = S.run.rules;\n  if (!loadThreshold.init || loadThreshold.run !== S.run.folder || loadThreshold.file !== S.run.results_file) {\n    loadThreshold.init = true; loadThreshold.run = S.run.folder; loadThreshold.file = S.run.results_file;\n    $("#thr").value = ru.brt_threshold; $("#bRule").value = ru.borderline_rule || "not_good";\n    const ct = S.models && S.models.contam_target != null ? S.models.contam_target : 0.02; $("#target").value = (100 * (1 - ct)).toFixed(1);\n  }\n  thrChanged();\n}\nfunction setThr(v) { $("#thr").value = clampT(v); thrChanged(); }\nfunction thrChanged() {\n  const t = clampT($("#thr").value);\n  $("#thrNum").textContent = t.toFixed(3); $("#thrBox").value = t.toFixed(3);\n  moveThrLine(t);\n  thrFetch();\n}\nconst thrFetch = debounce(async function thrFetchNow() {\n  const t = clampT($("#thr").value), tgt = +$("#target").value / 100;\n  try { TH = await api("threshold", {threshold: t, borderline_rule: $("#bRule").value, target: tgt}); } catch (e) { return err(e); }\n  const cur = TH.current, tr = TH.trained, lk = (v, l) => `${l} <button class="linkb" onclick="setThr(${v})">${(+v).toFixed(3)}</button>`;\n  const pr = [[tr.brt_threshold, "Training value"], [cur.brt_threshold, "Current results"]].filter((x, i, a) => x[0] != null && a.findIndex(y => +y[0] === +x[0]) === i).map(([v, l]) => lk(v, l));\n  if (TH.suggested) pr.push(`<span style="white-space:nowrap">Suggested from your labels <button class="b small p" onclick="setThr(${TH.suggested.t})">${TH.suggested.t.toFixed(3)}</button></span>`);\n  $("#thrPresets").innerHTML = pr.join(" · ");\n  const row = (l, k) => { const a = TH.now[k] || 0, b = TH.new[k] || 0, d = b - a; return `<tr><td>${l}</td><td>${fmtN(a)}</td><td><b>${fmtN(b)}</b></td><td style="color:${d ? "var(--ink)" : "var(--ink3)"}">${d > 0 ? "+" : ""}${fmtN(d)}</td></tr>`; };\n  $("#impact").innerHTML = `<tr><th>Recordings</th><th>Now</th><th>At ${t.toFixed(3)}</th><th>Change</th></tr>` + row("Good (both)", "agree_good") + row("Bad (both)", "agree_bad") + row("Disagree", "disagree") + row("BRT says Good", "brt_good");\n  const h = TH.here, nv = TH.n_validated, src = Object.entries(TH.sources);\n  let v = "";\n  if (!nv) v = `<p class="small muted" style="margin:0">Label some recordings in <a href="#" onclick="showTab(\'validate\');return false">Validate</a>, ideally from <b>BRT says Good</b>, to see how well this threshold works.</p>`;\n  else {\n    const met = h.clean != null && h.clean >= tgt - 1e-12;\n    v = `<div class="metric"><div><span>Clean rate <button class="qm" type="button" data-h="clean">?</button></span><b style="color:${h.clean == null ? "var(--ink3)" : met ? "var(--goodink)" : "var(--ink)"}">${pct(h.clean)}</b><span>of ${fmtN(h.n_sel)} accepted</span></div>\n      <div><span>Good kept <button class="qm" type="button" data-h="kept">?</button></span><b>${pct(h.recall, 0)}</b><span>of ${fmtN(TH.n_val_good)} you said Good</span></div></div>\n      <div class="small muted">From ${fmtN(nv)} labelled recordings (${src.map(([k, n]) => `${esc(k)}: ${n}`).join("; ")}). Target clean rate ${(100 * tgt).toFixed(1)}%${h.clean == null ? "" : met ? " <span style=\'color:var(--goodink)\'>✓ met</span>" : " – not met"}.</div>`;\n    if (src.length && src.every(([k]) => k === "Models disagree")) v += note("warn", "All labels come from recordings where the models <b>disagreed</b>, which are harder than average. For a fair picture, also label a sample from <b>BRT says Good</b>.");\n  }\n  $("#valReadout").innerHTML = v;\n  thrFigure($("#thrFig"), TH, t, tgt);\n  $("#btnApply").disabled = (Math.abs(t - +cur.brt_threshold) < 1e-9 && $("#bRule").value === (cur.borderline_rule || "not_good"));\n}, 120);\nasync function applyThr() {\n  const t = clampT($("#thr").value);\n  const ok = await dialog("Re-classify with this threshold?", `<p>All recordings will be re-classified with BRT threshold <b>${t.toFixed(3)}</b>. This takes a moment, because the models\' probabilities are already saved.</p><p>A new results file is written. Your current file <span class="mono">${esc(S.run.results_file)}</span> is kept unchanged, your labels are carried over, and later labels go into the new file.</p>`, [{label: "Cancel"}, {label: "Re-classify", primary: true, value: 1}]);\n  if (!ok) return;\n  try { const r = await api("apply_threshold", {threshold: t, borderline_rule: $("#bRule").value}); S.run = r.run; loadThreshold.file = S.run.results_file; renderHeader(); thrChanged();\n    dialog("Re-classified", `<p>New results file:</p><p class="mono small" style="word-break:break-all">${esc(r.run.results_path)}</p>`, [{label: "Open results folder", value: 1}, {label: "See results", primary: true, value: 2}]).then(v => { if (v === 1) api("open_folder", {}).catch(err); if (v === 2) showTab("results"); });\n  } catch (e) { err(e); }\n}\n\n/* one figure, one x-axis (BRT probability of Good = threshold): all recordings, your labels, clean rate and good kept */\nconst TF = {W: 900, l: 56, r: 14};\nfunction moveThrLine(t) {\n  const box = $("#thrFig"), iw = TF.W - TF.l - TF.r, x = TF.l + t * iw;\n  $$(".thrline", box).forEach(l => { l.setAttribute("x1", x); l.setAttribute("x2", x); });\n  const a = $(".accreg", box); if (a) { a.setAttribute("x", x); a.setAttribute("width", Math.max(0, TF.W - TF.r - x)); }\n}\nfunction thrFigure(box, TH, thr, target) {\n  const {W, l, r} = TF, iw = W - l - r, X = v => l + v * iw;\n  const A = {t: 22, h: 110}, B = {t: 160, h: 44}, C = {t: 232, h: 100}, axY = C.t + C.h, H = axY + 40;\n  const col = {Good: "var(--good)", Borderline: "var(--warn)", Bad: "var(--bad)"};\n  let s = `<svg class="tf" viewBox="0 0 ${W} ${H}" role="img" aria-label="Recordings and your labels by BRT probability">`;\n  s += `<rect class="accreg" x="${X(thr)}" y="${A.t - 6}" width="${Math.max(0, W - r - X(thr))}" height="${axY - A.t + 6}" fill="var(--accsoft)" opacity=".75"/>`;\n  // panel A: all recordings\n  const hist = TH.hist, tot = hist.map(b => b.Good + b.Borderline + b.Bad), nice = niceMax(Math.max(1, ...tot)), yA = v => A.t + A.h - v / nice * A.h, bw = iw / hist.length;\n  s += `<text x="${l}" y="${A.t - 8}" style="fill:var(--ink);font-weight:600">All recordings in this run</text>`;\n  [0, nice / 2, nice].filter(v => Number.isInteger(v)).forEach(v => s += `<line x1="${l}" x2="${W - r}" y1="${yA(v)}" y2="${yA(v)}" stroke="var(--grid)"/><text x="${l - 8}" y="${yA(v) + 4}" text-anchor="end">${fmtN(Math.round(v))}</text>`);\n  hist.forEach((b, i) => { let acc = 0; ["Good", "Borderline", "Bad"].forEach(k => { if (!b[k]) return; const y0 = yA(acc), y1 = yA(acc + b[k]); acc += b[k]; s += `<rect x="${l + i * bw + 1}" y="${y1}" width="${bw - 2}" height="${Math.max(0.5, y0 - y1 - (acc < tot[i] ? 1 : 0))}" fill="${col[k]}"/>`; }); });\n  // panel B: your labels\n  s += `<text x="${l}" y="${B.t - 10}" style="fill:var(--ink);font-weight:600">Recordings you labelled</text>`;\n  const val = TH.validated || [];\n  [["Good", 0], ["Bad", 1]].forEach(([k, i]) => { const yc = B.t + 11 + 22 * i; s += `<line x1="${l}" x2="${W - r}" y1="${yc}" y2="${yc}" stroke="var(--grid)"/><text x="${l - 8}" y="${yc + 4}" text-anchor="end" style="fill:${k === "Good" ? "var(--goodink)" : "var(--badink)"}">${k}</text>`; });\n  if (!val.length) s += `<text x="${l + iw / 2}" y="${B.t + 26}" text-anchor="middle">none yet</text>`;\n  // panel C: clean rate and good kept\n  const yC = v => C.t + C.h - v * C.h, cv = TH.curve || [];\n  s += `<text x="${l}" y="${C.t - 10}" style="fill:var(--ink);font-weight:600">Measured on your labels:</text><rect x="${l + 216}" y="${C.t - 21}" width="11" height="11" rx="2" fill="var(--s1)"/><text x="${l + 232}" y="${C.t - 10}">clean rate</text><rect x="${l + 320}" y="${C.t - 21}" width="11" height="11" rx="2" fill="var(--s2)"/><text x="${l + 336}" y="${C.t - 10}">good kept</text>`;\n  [0, .5, 1].forEach(v => s += `<line x1="${l}" x2="${W - r}" y1="${yC(v)}" y2="${yC(v)}" stroke="var(--grid)"/><text x="${l - 8}" y="${yC(v) + 4}" text-anchor="end">${v * 100}%</text>`);\n  if (cv.some(c => c.clean != null)) {\n    s += `<line x1="${l}" x2="${W - r}" y1="${yC(target)}" y2="${yC(target)}" stroke="var(--s1)" stroke-dasharray="2 4"/><text x="${l + 4}" y="${yC(target) + 13}" style="fill:var(--ink2)">target ${(100 * target).toFixed(1)}%</text>`;\n    const path = k => { let d = "", on = false; cv.forEach(c => { if (c[k] == null) { on = false; return; } d += (on ? "L" : "M") + X(c.t).toFixed(1) + "," + yC(c[k]).toFixed(1); on = true; }); return d; };\n    s += `<path d="${path("clean")}" fill="none" stroke="var(--s1)" stroke-width="2"/><path d="${path("recall")}" fill="none" stroke="var(--s2)" stroke-width="2"/>`;\n  } else s += `<text x="${l + iw / 2}" y="${C.t + C.h / 2}" text-anchor="middle">appears once you have labelled recordings</text>`;\n  // shared x-axis and the threshold line\n  s += `<line x1="${l}" x2="${W - r}" y1="${axY}" y2="${axY}" stroke="var(--axis)"/>` + [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1].map(v => `<line x1="${X(v)}" x2="${X(v)}" y1="${axY}" y2="${axY + 4}" stroke="var(--axis)"/><text x="${X(v)}" y="${axY + 16}" text-anchor="middle">${v.toFixed(1)}</text>`).join("");\n  s += `<text x="${l + iw / 2}" y="${H - 4}" text-anchor="middle">BRT probability that the recording is Good</text>`;\n  s += `<line class="thrline" x1="${X(thr)}" x2="${X(thr)}" y1="${A.t - 6}" y2="${axY}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="5 4"/>`;\n  s += `<line class="cx" x1="0" x2="0" y1="${A.t}" y2="${axY}" stroke="var(--axis)" style="display:none"/>`;\n  s += `<rect class="ov" x="${l}" y="${A.t - 6}" width="${iw}" height="${axY - A.t + 6}" fill="transparent" style="cursor:ew-resize;touch-action:none"/>`;\n  val.forEach((v, k) => { const j = ((k * 9301 + 49297) % 233280) / 233280 - .5, yc = B.t + 11 + 22 * (v.label === "Good" ? 0 : 1) + j * 10;\n    s += `<circle class="pt" data-k="${k}" cx="${X(v.p)}" cy="${yc}" r="4.5" fill="${col[v.label]}" stroke="#fff" stroke-width="1.5" style="cursor:pointer"/>`; });\n  box.innerHTML = s + "</svg>";\n  const svg = $("svg", box), ov = $(".ov", box), cx = $(".cx", box);\n  const toV = e => { const br = svg.getBoundingClientRect(); return { v: ((e.clientX - br.left) * W / br.width - l) / iw, y: (e.clientY - br.top) * H / br.height }; };\n  let drag = false;\n  ov.onpointerdown = e => { e.preventDefault(); drag = true; ov.setPointerCapture(e.pointerId); tipOff(box); setThr(toV(e).v.toFixed(3)); };\n  ov.onpointerup = e => { drag = false; try { ov.releasePointerCapture(e.pointerId); } catch (_) {} };\n  ov.onpointermove = e => {\n    const {v, y} = toV(e); if (drag) { setThr(v.toFixed(3)); return; }\n    const br = box.getBoundingClientRect(), px = e.clientX - br.left, py = e.clientY - br.top;\n    if (y < A.t + A.h) { const i = Math.max(0, Math.min(hist.length - 1, Math.floor(v * hist.length))), b = hist[i];\n      cx.style.display = "none"; tipOn(box, `<b>P(Good) ${b.lo.toFixed(2)}–${b.hi.toFixed(2)}</b>: ${fmtN(tot[i])} recordings<br>Ordinal Good ${fmtN(b.Good)} · Borderline ${fmtN(b.Borderline)} · Bad ${fmtN(b.Bad)}`, px, py); }\n    else if (y > C.t && cv.some(c => c.clean != null)) { const c = cv.reduce((a, b) => Math.abs(b.t - v) < Math.abs(a.t - v) ? b : a);\n      cx.setAttribute("x1", X(c.t)); cx.setAttribute("x2", X(c.t)); cx.style.display = "";\n      tipOn(box, `<b>Threshold ${c.t.toFixed(3)}</b><br>Clean rate ${pct(c.clean)} (${fmtN(c.n_sel)} accepted)<br>Good kept ${pct(c.recall, 0)}`, px, py); }\n    else { cx.style.display = "none"; tipOff(box); }\n  };\n  ov.onpointerleave = () => { if (!drag) { tipOff(box); cx.style.display = "none"; } };\n  $$(".pt", box).forEach(c => { const v = val[+c.dataset.k]; c.onmousemove = e => { const br = box.getBoundingClientRect(); tipOn(box, `<b>${esc(v.name)}</b><br>You said ${v.label} · P(Good) ${v.p.toFixed(3)}<br><span class="muted">click to open</span>`, e.clientX - br.left, e.clientY - br.top); }; c.onmouseleave = () => tipOff(box); c.onclick = () => openItem(v.id); });\n}\n\n/* ---------- start ---------- */\n(async () => {\n  try { await refresh(); } catch (e) { stopped(); return; }\n  const want = location.hash.slice(1);\n  showTab(want && $("#tab-" + want) ? want : (S.engine.ready && S.run ? "results" : "classify"));\n  if (S.job && S.job.state === "running") startPolling();\n  setInterval(() => api("ping").catch(() => {}), 60000);\n  initHelp();\n})();\n</script>\n</body>\n</html>\n'
if HTML_PAGE is None:
    HTML_PAGE = (Path(__file__).with_name("ui.html")).read_text("utf-8")

API = {name[4:]: name for name in dir(App) if name.startswith("api_")}
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; "
       "media-src 'self'; connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")
MIME = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg",
        ".aif": "audio/aiff", ".aiff": "audio/aiff"}


class Handler(BaseHTTPRequestHandler):
    server_version = "RQC/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _host_ok(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def _send(self, code, body, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, default=str).encode(), "application/json")

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        APP.last_seen = time.time()
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if q.get("t") != TOKEN:
            return self._send(403, ("Please open the app from its launcher (the link needs its session key)."
                                    ).encode(), "text/plain; charset=utf-8")
        try:
            if u.path == "/":
                page = HTML_PAGE.replace("__TOKEN__", TOKEN).replace("__VERSION__", VERSION)
                return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8", {"Content-Security-Policy": CSP})
            if u.path == "/icon.svg":
                return self._send(200, ICON_SVG.encode(), "image/svg+xml")
            if u.path == "/api/spec":
                run = APP._need_run()
                rec = run.records[int(q["id"])]
                fmax = q.get("fmax")
                png = spectrogram_cached(rec["file"], width=min(int(q.get("w", 900)), 2400),
                                         height=min(int(q.get("h", 220)), 800),
                                         fmax=float(fmax) if fmax not in (None, "", "full") else None,
                                         mode=q.get("mode", "fixed"), lo=float(q.get("lo", -100)),
                                         hi=float(q.get("hi", -20)))
                return self._send(200, png, "image/png")
            if u.path == "/api/audio":
                run = APP._need_run()
                p = playable_audio(run.records[int(q["id"])]["file"], force=q.get("convert") == "1")
                return self._file(p, MIME.get(os.path.splitext(p)[1].lower(), "application/octet-stream"))
            if u.path == "/api/example":
                ex = EXAMPLES[int(q["i"])]
                if q.get("kind") == "png":
                    import base64
                    return self._send(200, base64.b64decode(ex["png"]), "image/png")
                return self._file(ex["audio_path"], ex["mime"])
        except Exception as e:
            log.exception("GET %s", u.path)
            return self._send(500, str(e).encode(), "text/plain; charset=utf-8")
        return self._send(404, b"not found", "text/plain")

    def _file(self, path, ctype):
        """Send a file (opened read-only) with support for byte ranges, which Safari and
        Chrome need to seek in audio."""
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        code = 200
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            else:
                start = max(0, size - int(b))
            end = min(end, size - 1)
            code = 206
        length = max(0, end - start + 1)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:  # read-only
            f.seek(start)
            left = length
            try:
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-Token") != TOKEN:
            return self._send(403, b"forbidden", "text/plain")
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self._send(403, b"forbidden", "text/plain")
        APP.last_seen = time.time()
        name = urlparse(self.path).path.rsplit("/", 1)[-1]
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if name == "shutdown":
                threading.Thread(target=lambda: (time.sleep(0.3), os._exit(0)), daemon=True).start()
                return self._json(200, {"ok": True})
            if name not in API:
                return self._json(404, {"error": "unknown action"})
            res = getattr(APP, API[name])(body)
            return self._json(200, res)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:
            log.exception("POST %s", name)
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})


# ---------------------------------------------------------------------------
# Start-up: single instance, server, browser
# ---------------------------------------------------------------------------
INSTANCE = DATA / "instance.json"


def local_urlopen(req, timeout):
    """Open a URL on this computer without any system proxy (work PCs often have one)."""
    import urllib.request
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def existing_instance():
    try:
        d = json.loads(INSTANCE.read_text("utf-8"))
        with local_urlopen(f"http://127.0.0.1:{d['port']}/icon.svg?t={d['token']}", timeout=2) as r:
            if r.status == 200:
                return d
    except Exception:
        return None
    return None


def open_browser(url):
    ff = shutil.which("firefox") if os.environ.get("ARU_PREFER_FIREFOX") else None
    if ff and not IS_WIN and not IS_MAC:
        subprocess.Popen([ff, "--new-tab", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    else:
        import webbrowser  # the user's default browser (Edge, Chrome, Firefox, Safari, ...)
        if not webbrowser.open(url):
            log.warning("could not open a browser; the address is %s", url)


def watchdog(server):
    while True:
        time.sleep(30)
        busy = APP.job and APP.job.state == "running"
        if not busy and time.time() - APP.last_seen > 20 * 60:
            log.info("idle for 20 minutes - shutting down")
            run = APP.run
            if run and run.dirty:
                try:
                    run.write_results()
                except Exception:
                    pass
            try:
                INSTANCE.unlink()
            except OSError:
                pass
            server.shutdown()
            return


def cli_selftest():
    """--selftest: check this installation without opening the page (used to test the
    Windows and Mac packages). Prints a short report and exits with 0 if everything passed."""
    rep = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
           "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__}
    ok = True
    try:
        global APP
        APP = App.__new__(App)  # just enough of the app for the self-test
        APP.settings, APP.models, APP.selftest = Settings(), ModelSet(DEFAULT_MODELS_TEXT, "built-in"), None
        APP.api_selftest({})
        st = APP.selftest
        rep["models_and_covariates"] = {k: st[k] for k in ("passed", "max_diff_ordinal", "max_diff_brt",
                                                           "covariates_max_rel_diff")}
        ok &= bool(st["passed"])
        fd, tmp = tempfile.mkstemp(suffix=".wav", dir=str(DATA))  # our own temporary test file
        with os.fdopen(fd, "wb") as f:
            f.write(COV.selftest_wav_bytes(0))
        try:
            with make_pool(2, APP.models, RUIDO_VARIANT) as ex:
                res = list(ex.map(_worker_score, [tmp, tmp]))
            png = spectrogram_cached(tmp, width=300, height=80)
            pa = playable_audio(tmp, force=True)
            rep["worker_processes"] = all(r["ok"] for r in res)
            # FLAC input: a lossless copy must give exactly the WAV's measurements
            data, sr = sf.read(tmp, dtype="int16", always_2d=True)
            tmpf = tmp[:-4] + ".flac"
            sf.write(tmpf, data, sr, format="FLAC", subtype="PCM_16")
            try:
                a, b = COV.compute_covariates(tmp, RUIDO_VARIANT), COV.compute_covariates(tmpf, RUIDO_VARIANT)
                rep["flac_identical_to_wav"] = all(a[k] == b[k] for k in a)
            finally:
                os.unlink(tmpf)
            ok &= rep["flac_identical_to_wav"]
            rep["spectrogram_png_bytes"] = len(png)
            rep["audio_conversion"] = os.path.getsize(pa) > 44
            ok &= rep["worker_processes"] and rep["audio_conversion"]
        finally:
            os.unlink(tmp)
    except Exception as e:
        log.exception("selftest")
        rep["error"] = f"{type(e).__name__}: {e}"
        ok = False
    rep["passed"] = bool(ok)
    text = json.dumps(rep, indent=2, default=str)
    (DATA / "selftest_report.json").write_text(text, "utf-8")
    print(text, flush=True)
    sys.exit(0 if ok else 1)


def detach(argv):
    """--detach: start the app as an independent background process and return at once
    (used by the macOS launcher, so that opening the app again just reopens the page)."""
    args = [sys.executable, *[f for f in ("-E", "-s", "-B") if getattr(sys.flags, {"-E": "ignore_environment",
            "-s": "no_user_site", "-B": "dont_write_bytecode"}[f])], os.path.abspath(__file__),
            *[a for a in argv if a != "--detach"]]
    kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "close_fds": True}
    if IS_WIN:
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    subprocess.Popen(args, **kw)


def stop_running(timeout=8):
    """--stop: ask a running copy of the app to save and quit (used by the Windows installer)."""
    try:
        d = json.loads(INSTANCE.read_text("utf-8"))
    except (OSError, ValueError):
        return 0
    import urllib.request
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{d['port']}/api/quit", data=b"{}", method="POST",
                                     headers={"X-Token": d["token"], "Content-Type": "application/json"})
        with local_urlopen(req, timeout=5) as r:
            res = json.loads(r.read())
        if res.get("need_confirm"):
            print("A task is running in the app; it was not stopped.")
            return 1
    except Exception:
        return 0  # not running
    t0 = time.time()
    while time.time() - t0 < timeout and existing_instance():
        time.sleep(0.3)
    return 0


def main(argv):
    global APP, PORT
    if "--detach" in argv:
        return detach(argv)
    if "--stop" in argv:
        sys.exit(stop_running())
    if "--uninstall-launcher" in argv:
        return uninstall_launcher()
    bootstrap(argv)
    global np, sf, Image, openpyxl, COV, MOD
    import numpy as np
    import soundfile as sf
    from PIL import Image
    import openpyxl
    COV = load_source_module("rqc_covariates", COVARIATES_SRC)
    MOD = load_source_module("rqc_models", MODELS_SRC)
    if "--selftest" in argv:
        return cli_selftest()
    load_examples()
    if "--install-launcher" in argv:
        return install_launcher()
    desktop, _, _ = _launcher_paths()
    if not IS_WIN and not IS_MAC and not getattr(sys, "frozen", False) and not desktop.exists():
        try:
            install_launcher(quiet=True)
            notify(f"Added '{APP_NAME}' to your app menu.")
        except OSError as e:
            log.warning("launcher: %s", e)
    no_browser = "--no-browser" in argv
    ex = existing_instance()
    if ex:
        if ex.get("version") == VERSION or "--port" in argv:
            url = f"http://127.0.0.1:{ex['port']}/?t={ex['token']}"
            if not no_browser:
                open_browser(url)
            print(url)
            return
        try:  # different version: ask the old one to stop
            req = __import__("urllib.request").request.Request(
                f"http://127.0.0.1:{ex['port']}/api/shutdown", data=b"{}", method="POST",
                headers={"X-Token": ex["token"], "Content-Type": "application/json"})
            local_urlopen(req, timeout=3)
            time.sleep(1)
        except Exception:
            pass
    port = 0
    if "--port" in argv:
        port = int(argv[argv.index("--port") + 1])
    APP = App()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    PORT = server.server_address[1]
    atomic_write_text(INSTANCE, json.dumps({"pid": os.getpid(), "port": PORT, "token": TOKEN, "version": VERSION}))
    try:
        os.chmod(INSTANCE, 0o600)
    except OSError:
        pass
    url = f"http://127.0.0.1:{PORT}/?t={TOKEN}"
    log.info("serving %s", url)
    print(f"{APP_NAME} {VERSION} is running at:\n  {url}\n(close this window or press Ctrl+C to stop)",
          flush=True)
    threading.Thread(target=watchdog, args=(server,), daemon=True).start()
    if not no_browser:
        threading.Timer(0.4, open_browser, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if APP.run and APP.run.dirty:
            try:
                APP.run.write_results()
            except Exception:
                pass
        try:
            if json.loads(INSTANCE.read_text("utf-8")).get("pid") == os.getpid():
                INSTANCE.unlink()
        except (OSError, ValueError):
            pass


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # needed by packaged (Windows/macOS) builds
    main(sys.argv[1:])
