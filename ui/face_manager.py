"""
ui/face_manager.py — Tkinter face database manager window.
"""

import platform
import threading
import logging

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

from core.config  import CFG
from core.faces   import FaceEngine, db_load, db_delete
from core.tts     import speak
from core.state   import face_capture_request

log = logging.getLogger("TK.ui")

_RESERVED_NAMES = frozenset({
    "tk","teak","take","tech","teke","decay","atk","htk","stk",
    "me","you","him","her","them","this","that","a","the","i",
    "okay","hey","save","person","someone","unknown","who","see","got",
})


def open_face_manager(face_eng: FaceEngine):
    if platform.system() == "Darwin":
        log.warning("[UI] macOS: Tk in secondary thread may be unstable.")

    win = tk.Tk()
    win.title("TK — Face Manager")
    win.geometry("500x440")
    win.configure(bg="#0d1117")

    tk.Label(
        win, text="TK  ·  Face Manager",
        font=("Consolas", 13, "bold"),
        bg="#0d1117", fg="#58a6ff",
    ).pack(pady=12)

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("FM.Treeview",
                    background="#161b22", foreground="#c9d1d9",
                    fieldbackground="#161b22", font=("Consolas", 10), rowheight=26)
    style.configure("FM.Treeview.Heading",
                    background="#21262d", foreground="#58a6ff",
                    font=("Consolas", 10, "bold"))
    style.map("FM.Treeview", background=[("selected", "#1f6feb")])

    tree = ttk.Treeview(win, style="FM.Treeview",
                         columns=("Name", "Photos"), show="headings", height=9)
    tree.heading("Name",   text="Name")
    tree.heading("Photos", text="Photos")
    tree.column("Name",   width=270)
    tree.column("Photos", width=110, anchor="center")
    tree.pack(padx=16, fill="both", expand=True)

    status_var = tk.StringVar(value="")
    tk.Label(win, textvariable=status_var,
             bg="#0d1117", fg="#3fb950",
             font=("Consolas", 9)).pack(pady=(4, 0))

    def refresh():
        tree.delete(*tree.get_children())
        db = db_load()
        if not db:
            tree.insert("", "end", values=("(no one registered yet)", "—"))
            return
        for name, paths in db.items():
            tree.insert("", "end", values=(name, len(paths)))

    refresh()

    def add_person():
        name = simpledialog.askstring("Add Person", "Enter name:", parent=win)
        if not name or not name.strip():
            return
        name = name.strip()
        if name.lower() in _RESERVED_NAMES:
            messagebox.showerror("Invalid Name",
                                 f"'{name}' is reserved. Choose a different name.",
                                 parent=win)
            return

        status_var.set(f"Capturing {name} …")
        with face_capture_request["lock"]:
            face_capture_request.update({"active": True, "name": name, "success": False})
            face_capture_request["done"].clear()
        speak(f"Registering {name}. Please look at the camera.")

        def _wait():
            done = face_capture_request["done"].wait(timeout=15)
            with face_capture_request["lock"]:
                success = face_capture_request["success"]
                face_capture_request["active"] = False
            if done and success:
                face_eng.reload()
                speak(f"{name} registered.")
                win.after(0, lambda: status_var.set(f"{name} registered!"))
            else:
                speak(f"Could not capture {name}.")
                win.after(0, lambda: status_var.set(f"Failed for {name}."))
            win.after(100, refresh)

        threading.Thread(target=_wait, daemon=True).start()

    def delete_person():
        sel = tree.selection()
        if not sel:
            return
        name = tree.item(sel[0])["values"][0]
        if str(name).startswith("("):
            return
        if messagebox.askyesno("Delete", f"Remove '{name}'?", parent=win):
            db_delete(name)
            face_eng.reload()
            speak(f"{name} removed.")
            status_var.set(f"'{name}' deleted.")
            refresh()

    btn_frame = tk.Frame(win, bg="#0d1117")
    btn_frame.pack(pady=10)
    for text, color, cmd in [
        ("Add",    "#1a7f37", add_person),
        ("Delete", "#b91c1c", delete_person),
        ("Close",  "#1d4ed8", win.destroy),
    ]:
        tk.Button(btn_frame, text=text, bg=color, fg="white",
                  font=("Consolas", 10, "bold"),
                  relief="flat", cursor="hand2",
                  command=cmd, padx=16, pady=8).pack(side="left", padx=6)

    win.mainloop()
