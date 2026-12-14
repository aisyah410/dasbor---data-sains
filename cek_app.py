# -*- coding: utf-8 -*-
"""Cek cepat: jalankan `python cek_app.py` setelah mengubah app.py."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent / "app.py"
LABEL = {
    0: "Stres rendah / tidak ada",
    1: "Stres sedang",
    2: "Stres tinggi",
}


def cek():
    for kelas, label in LABEL.items():
        at = AppTest.from_file(str(APP), default_timeout=90)
        at.session_state["preset"] = kelas
        at.run()
        at.button(key="muat").click().run()
        at.button(key="jalankan").click().run()

        hasil = [m.value for m in at.subheader if m.value == label]
        assert not at.exception, f"Kelas {kelas}: exception {at.exception}"
        assert hasil, f"Kelas {kelas}: label '{label}' tidak muncul"
        print(f"kelas {kelas}: OK")

    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.button(key="reset").click().run()
    assert not at.exception, f"Reset: exception {at.exception}"
    print("reset: OK")


if __name__ == "__main__":
    try:
        cek()
    except Exception as e:
        print("GAGAL:", e)
        sys.exit(1)
