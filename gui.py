"""Self-contained Tkinter front-end for the PDF tab -> GP5 converter."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if getattr(sys, "frozen", False):
    HERE = Path(sys.executable).resolve().parent
    _BUNDLE = Path(getattr(sys, "_MEIPASS", HERE))
else:
    HERE = Path(__file__).resolve().parent
    _BUNDLE = HERE
sys.path.insert(0, str(_BUNDLE / "vendor"))
sys.path.insert(0, str(_BUNDLE))
import writer


# ---- 28-day trial ----
TRIAL_DAYS = 28
_TRIAL_SALT = "pdf2gp-trial-v1-niu"

def _trial_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home())
    return Path(base) / ".pdf2gp_trial.dat"

def _trial_sign(first: float, last: float) -> str:
    return hashlib.sha256(f"{_TRIAL_SALT}|{first:.0f}|{last:.0f}".encode()).hexdigest()

def check_trial():
    """Return (ok, remaining_days, message). Locks on clock rollback/tamper/expiry."""
    now = time.time()
    path = _trial_path()
    first = last = None
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            first, last = float(data["f"]), float(data["l"])
            if data.get("s") != _trial_sign(first, last):
                return False, 0, "试用记录已损坏，无法继续使用。"
        except Exception:
            return False, 0, "试用记录已损坏，无法继续使用。"
    if first is None:
        first = last = now
    if now < last - 300:  # clock moved backwards >5 min
        return False, 0, "检测到系统时间被回拨，试用已锁定。"
    elapsed = now - first
    if elapsed > TRIAL_DAYS * 86400:
        return False, 0, f"{TRIAL_DAYS} 天试用期已结束，感谢使用。"
    remaining = max(1, math.ceil(TRIAL_DAYS - elapsed / 86400))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"f": first, "l": now, "s": _trial_sign(first, now)}), encoding="utf-8")
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetFileAttributesW(str(path), 0x02)  # hidden
    except Exception:
        pass
    return True, remaining, f"试用版 · 剩余 {remaining} 天"

INK = "#203238"
MUTED = "#5a6d76"
ACCENT = "#176b87"
BG = "#f2f6f7"


class App:
    def __init__(self, root: tk.Tk, trial_msg: str = ""):
        self.trial_msg = trial_msg
        self.root = root
        self.files: list[Path] = []
        self.known: set[str] = set()
        self.events: queue.Queue = queue.Queue()
        self.running = False
        self.cancel = threading.Event()
        self.results: list[dict] = []
        self.errors: list[tuple[str, str]] = []
        root.title("PDF 六线谱 → GP5 · 牛牛谱译（试用版）" + (f" · {trial_msg}" if trial_msg else ""))
        root.geometry("940x700")
        root.minsize(780, 600)
        root.configure(bg=BG)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=INK, font=("Microsoft YaHei UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=INK)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TButton", padding=(13, 7), background="#e1ecef", bordercolor="#cddde1")
        style.map("TButton", background=[("active", "#d1e3e8"), ("disabled", "#ecf1f3")])
        style.configure("Go.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT, font=("Microsoft YaHei UI", 10, "bold"), padding=(20, 8))
        style.map("Go.TButton", background=[("active", "#0e536a"), ("disabled", "#94b4bf")], foreground=[("disabled", "#ecf4f6")])
        style.configure("Treeview", rowheight=29, background="white", fieldbackground="white")
        style.configure("Treeview.Heading", background="#dfeaed", font=("Microsoft YaHei UI", 9, "bold"))
        header = tk.Frame(root, bg=ACCENT, height=92)
        header.pack(fill="x"); header.pack_propagate(False)
        hi = tk.Frame(header, bg=ACCENT); hi.pack(fill="both", expand=True, padx=26)
        tk.Label(hi, text="PDF 六线谱 → Guitar Pro 5", bg=ACCENT, fg="white", font=("Microsoft YaHei UI", 20, "bold")).pack(anchor="w", pady=(15, 2))
        tk.Label(hi, text="读取矢量六线谱，输出可编辑的 .gp5" + (f"　|　{trial_msg}" if trial_msg else ""), bg=ACCENT, fg="#c5e2eb").pack(anchor="w")
        body = ttk.Frame(root, padding=(24, 16, 24, 16)); body.pack(fill="both", expand=True)
        bar = ttk.Frame(body); bar.pack(fill="x")
        self.add_btn = ttk.Button(bar, text="＋ 添加 PDF", command=self.choose)
        self.add_btn.pack(side="left")
        self.remove_btn = ttk.Button(bar, text="移除选中", command=self.remove)
        self.remove_btn.pack(side="left", padx=(8, 0))
        self.clear_btn = ttk.Button(bar, text="清空列表", command=self.clear)
        self.clear_btn.pack(side="left", padx=(8, 0))
        self.count_var = tk.StringVar(value="尚未添加 PDF")
        ttk.Label(bar, textvariable=self.count_var, style="Muted.TLabel").pack(side="right")
        wrap = ttk.Frame(body); wrap.pack(fill="both", expand=True, pady=(10, 12))
        self.tree = ttk.Treeview(wrap, columns=("name", "status"), show="headings", height=10, selectmode="extended")
        self.tree.heading("name", text="PDF 文件", anchor="w")
        self.tree.heading("status", text="转换状态", anchor="w")
        self.tree.column("name", width=430, stretch=True)
        self.tree.column("status", width=330, stretch=True)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.tree.tag_configure("ok", foreground="#146c4c"); self.tree.tag_configure("bad", foreground="#b42318")
        settings = ttk.LabelFrame(body, text=" 输出设置 ", padding=(14, 10))
        settings.pack(fill="x")
        ttk.Label(settings, text="保存到").pack(side="left")
        self.dest_var = tk.StringVar(value=str(HERE / "GP5输出"))
        self.dest_entry = ttk.Entry(settings, textvariable=self.dest_var)
        self.dest_entry.pack(side="left", fill="x", expand=True, padx=8)
        self.folder_btn = ttk.Button(settings, text="选择…", command=self.folder); self.folder_btn.pack(side="left")
        self.open_btn = ttk.Button(settings, text="打开文件夹", command=self.open_folder); self.open_btn.pack(side="left", padx=(8, 0))
        note = ("说明：已识别 P.M.闷音、let ring、推弦、滑音、击勾弦、揉弦、泛音，以及断奏、重音、拍弦/勾弦拨奏；"
                "自动分轨、分小节、识别拍号变化与常见调弦。节奏仍暂用等时值占位并补休止，不代表原谱节奏；"
                "和弦内技巧的具体弦位、跨行虚线与无标签滑音请在 GP 中核对。")
        tk.Label(body, text=note, bg="#e5f0f4", fg=MUTED, justify="left", wraplength=880, padx=12, pady=9).pack(fill="x", pady=(12, 8))
        bottom = ttk.Frame(body); bottom.pack(fill="x")
        self.start_btn = ttk.Button(bottom, text="开始转换", style="Go.TButton", command=self.start); self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bottom, text="停止", command=self.stop, state="disabled"); self.stop_btn.pack(side="left", padx=(8, 12))
        self.progress = ttk.Progressbar(bottom, maximum=1, mode="determinate"); self.progress.pack(side="left", fill="x", expand=True)
        self.summary_var = tk.StringVar(value="添加 PDF 后点击“开始转换”。原 PDF 不会被改动。")
        ttk.Label(body, textvariable=self.summary_var, style="Muted.TLabel", wraplength=880).pack(fill="x", pady=(10, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def choose(self):
        paths = filedialog.askopenfilenames(title="选择吉他六线谱 PDF", filetypes=[("PDF 文件", "*.pdf")])
        for p in paths:
            path = Path(p).resolve()
            key = os.path.normcase(str(path))
            if key not in self.known:
                self.known.add(key); self.files.append(path)
                self.tree.insert("", "end", iid=str(len(self.files) - 1), values=(path.name, "待转换"))
        self.refresh_count()

    def refresh_count(self):
        self.count_var.set(f"共 {len(self.files)} 个 PDF" if self.files else "尚未添加 PDF")

    def remove(self):
        if self.running: return
        for iid in sorted(self.tree.selection(), key=lambda x: int(x), reverse=True):
            idx = int(iid); self.known.discard(os.path.normcase(str(self.files[idx])))
            self.files.pop(idx); self.tree.delete(iid)
        # Rebuild iids after removal.
        # Tk requires stable unique ids; easiest is recreate rows.
        for iid in self.tree.get_children(): self.tree.delete(iid)
        for i, p in enumerate(self.files): self.tree.insert("", "end", iid=str(i), values=(p.name, "待转换"))
        self.refresh_count()

    def clear(self):
        if self.running: return
        self.files.clear(); self.known.clear()
        for iid in self.tree.get_children(): self.tree.delete(iid)
        self.progress.configure(value=0, maximum=1)
        self.summary_var.set("列表已清空。原 PDF 和已生成的 GP5 不会被删除。")
        self.refresh_count()

    def folder(self):
        p = filedialog.askdirectory(title="选择输出文件夹")
        if p: self.dest_var.set(p)

    def open_folder(self):
        try:
            p = Path(self.dest_var.get().strip()).expanduser(); p.mkdir(parents=True, exist_ok=True)
            os.startfile(str(p))
        except Exception as exc:
            messagebox.showerror("无法打开文件夹", str(exc))

    def set_running(self, running: bool):
        self.running = running
        for w in (self.add_btn, self.remove_btn, self.clear_btn, self.dest_entry, self.folder_btn, self.open_btn):
            w.configure(state="disabled" if running else "normal")
        self.start_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")

    def start(self):
        if self.running: return
        if not self.files:
            messagebox.showinfo("还没有 PDF", "请先添加一个或多个 PDF 六线谱。")
            return
        dest_text = self.dest_var.get().strip()
        if not dest_text:
            messagebox.showinfo("请选择保存位置", "请选择输出文件夹。")
            return
        self.cancel.clear(); self.results.clear(); self.errors.clear()
        self.set_running(True)
        self.progress.configure(maximum=len(self.files), value=0)
        self.summary_var.set("正在识别与写出，请稍候…")
        for i in range(len(self.files)): self.tree.item(str(i), values=(self.files[i].name, "等待中"), tags=())
        threading.Thread(target=self.worker, args=(Path(dest_text).expanduser().resolve(),), daemon=True).start()

    def worker(self, dest: Path):
        try:
            dest.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self.events.put(("fatal", "无法创建输出文件夹：" + str(exc))); return
        for i, path in enumerate(self.files):
            if self.cancel.is_set():
                self.events.put(("cancelled", i)); continue
            self.events.put(("status", i, "识别中…"))
            try:
                out = dest / (path.stem + ".gp5")
                report = writer.convert_pdf(path, out)
                report["source"] = str(path)
                (dest / (path.stem + ".report.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                self.events.put(("ok", i, report))
            except Exception as exc:
                self.events.put(("bad", i, f"{type(exc).__name__}: {exc}"))
        self.events.put(("finished",))

    def stop(self):
        self.cancel.set(); self.stop_btn.configure(state="disabled"); self.summary_var.set("将在当前文件完成后停止…")

    def poll(self):
        try:
            while True:
                ev = self.events.get_nowait(); kind = ev[0]
                if kind == "status":
                    self.tree.item(str(ev[1]), values=(self.files[ev[1]].name, ev[2]))
                elif kind == "ok":
                    i, rep = ev[1], ev[2]; self.results.append(rep)
                    notes = sum(t["notes"] for t in rep["tracks"])
                    self.tree.item(str(i), values=(self.files[i].name, f"✓ 完成：{len(rep['tracks'])} 轨 / {notes} 音符"), tags=("ok",))
                    self.progress.configure(value=self.progress.cget("value") + 1)
                elif kind == "bad":
                    i, msg = ev[1], ev[2]; self.errors.append((self.files[i].name, msg))
                    self.tree.item(str(i), values=(self.files[i].name, "失败：" + msg[:120]), tags=("bad",))
                    self.progress.configure(value=self.progress.cget("value") + 1)
                elif kind == "cancelled":
                    self.tree.item(str(ev[1]), values=(self.files[ev[1]].name, "已跳过（已停止）"))
                    self.progress.configure(value=self.progress.cget("value") + 1)
                elif kind == "fatal":
                    self.errors.append(("输出文件夹", ev[1])); messagebox.showerror("输出失败", ev[1]); self.events.put(("finished",))
                elif kind == "finished":
                    self.set_running(False)
                    self.summary_var.set(f"本次完成：{len(self.results)} 个成功，{len(self.errors)} 个失败。输出为 GP5 初稿，请打开核对节奏与技巧。")
                    if self.errors:
                        messagebox.showwarning("部分 PDF 未能转换", "\n".join(f"• {n}：{m}" for n, m in self.errors[:6]))
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(100, self.poll)

    def close(self):
        if self.running and not messagebox.askokcancel("正在转换", "仍在转换，确定停止并退出吗？"):
            return
        self.cancel.set(); self.root.destroy()


if __name__ == "__main__":
    _ok, _remain, _msg = check_trial()
    root = tk.Tk()
    if not _ok:
        root.withdraw()
        messagebox.showerror("试用结束", _msg)
        root.destroy()
        sys.exit(0)
    App(root, _msg); root.mainloop()
