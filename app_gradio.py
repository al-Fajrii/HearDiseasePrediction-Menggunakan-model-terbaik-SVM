"""
app_gradio.py
=============
CardioCDSS — Cek Risiko Jantung & Pendamping Konsultasi Dokter (Gradio).

Dirancang khusus bagi pasien:
  - Bahasa langsung ke inti tanpa istilah teknis yang membingungkan
  - Grafik faktor pemicu dua arah yang rapi dan bebas teks bertumpuk
  - Daftar poin diskusi praktis sebagai pendamping pemeriksaan/vonis dokter

Jalankan dengan:
    python app_gradio.py
"""

import html
import os
import sys
from typing import List, Tuple

import gradio as gr
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(BASE_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predict import get_model_metadata, predict

SEX_MAP = {"Laki-laki": 1, "Perempuan": 0}
SEX_REV = {1: "Laki-laki", 0: "Perempuan"}

CP_MAP = {
    "Dada terasa ditekan / berat saat beraktivitas": 1,
    "Nyeri dada ringan / tidak menentu": 2,
    "Nyeri bukan dari jantung (otot / lambung)": 3,
    "Tidak ada nyeri dada khas (hanya mudah lelah / sesak)": 4,
}
CP_REV = {v: k for k, v in CP_MAP.items()}

FBS_MAP = {"Normal (≤ 120 mg/dL)": 0, "Tinggi (> 120 mg/dL)": 1}
FBS_REV = {v: k for k, v in FBS_MAP.items()}

ECG_MAP = {
    "Normal / Belum pernah EKG": 0,
    "Ada perubahan gelombang ST-T": 1,
    "Penebalan otot jantung kiri (LVH)": 2,
}
ECG_REV = {v: k for k, v in ECG_MAP.items()}

ANGINA_MAP = {"Tidak": 0, "Ya, muncul saat beraktivitas": 1}
ANGINA_REV = {v: k for k, v in ANGINA_MAP.items()}

SLOPE_MAP = {
    "Menanjak / Normal (Upsloping)": 1,
    "Mendatar (Flat)": 2,
    "Menurun (Downsloping)": 3,
}
SLOPE_REV = {v: k for k, v in SLOPE_MAP.items()}

HEALTHY_REF = {
    "age": 45.0, "sex": 0, "chest pain type": 2, "resting bp s": 118.0,
    "cholesterol": 188.0, "fasting blood sugar": 0, "resting ecg": 0,
    "max heart rate": 165.0, "exercise angina": 0, "oldpeak": 0.0, "ST slope": 1,
}

FEATURE_NAMES = {
    "age": "Usia",
    "sex": "Jenis Kelamin",
    "chest pain type": "Keluhan Dada",
    "resting bp s": "Tekanan Darah",
    "cholesterol": "Kolesterol Total",
    "fasting blood sugar": "Gula Darah Puasa",
    "resting ecg": "Rekam Jantung (EKG)",
    "max heart rate": "Detak Jantung Maks",
    "exercise angina": "Nyeri Saat Aktivitas",
    "oldpeak": "Penurunan Segmen ST",
    "ST slope": "Arah Segmen ST",
}


def run_screening(
    age,
    sex_label,
    cp_label,
    resting_bp,
    cholesterol,
    fbs_label,
    ecg_label,
    max_hr,
    angina_label,
    oldpeak,
    slope_label,
):
    raw_input = {
        "age": float(age),
        "sex": SEX_MAP[sex_label],
        "chest pain type": CP_MAP[cp_label],
        "resting bp s": float(resting_bp),
        "cholesterol": float(cholesterol),
        "fasting blood sugar": FBS_MAP[fbs_label],
        "resting ecg": ECG_MAP[ecg_label],
        "max heart rate": float(max_hr),
        "exercise angina": ANGINA_MAP[angina_label],
        "oldpeak": float(oldpeak),
        "ST slope": SLOPE_MAP[slope_label],
    }

    res = predict(raw_input)
    prob_sakit = res["prob_sakit"]
    prob_pct = prob_sakit * 100.0
    thr_pct = res["threshold"] * 100.0

    if prob_pct >= max(65.0, thr_pct + 25.0):
        bg, brd, fg, badge = "#FDECEC", "#F5B5B5", "#991B1B", "🔴 RISIKO TINGGI · SEGERA KONSULTASI DOKTER"
        title_txt = "Indikasi Risiko Tinggi Penyakit Jantung"
        advice = "Hasil pemeriksaan Anda memiliki kemiripan kuat dengan pola gangguan jantung koroner. Segera bawa hasil ini ke dokter atau spesialis jantung (Sp.JP) untuk pemeriksaan pasti."
    elif res["label"] == 1:
        bg, brd, fg, badge = "#FEF6E0", "#F3D47E", "#92400E", "🟡 PERLU PEMERIKSAAN KONFIRMASI DOKTER"
        title_txt = "Ditemukan Tanda Risiko yang Perlu Dikonfirmasi"
        advice = "Beberapa parameter Anda melewati batas aman skrining awal. Jadwalkan konsultasi dokter untuk memastikan apakah diperlukan rekam jantung ulang atau pemeriksaan lanjutan."
    else:
        bg, brd, fg, badge = "#E8F7F1", "#A7DFC8", "#065F46", "🟢 INDIKASI RISIKO RENDAH"
        title_txt = "Risiko Penyakit Jantung Saat Ini Rendah"
        advice = "Parameter yang Anda masukkan tidak mengarah pada tanda bahaya penyakit jantung koroner saat ini. Pertahankan pola hidup sehat dan kontrol berkala."

    # Hitung Faktor yang Mempengaruhi Risiko (Bebas Tabrakan Teks)
    impacts: List[Tuple[str, float]] = []
    for k, lbl in FEATURE_NAMES.items():
        alt_d = dict(raw_input)
        alt_d[k] = HEALTHY_REF[k]
        d_p = (prob_sakit - predict(alt_d)["prob_sakit"]) * 100.0
        if abs(d_p) >= 0.2:
            impacts.append((lbl, round(d_p, 1)))
    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    impacts = impacts[:6]

    max_abs = max([abs(x[1]) for x in impacts] + [5.0])
    impact_rows = ""
    for lbl, dp in impacts:
        w = min(98.0, max(5.0, (abs(dp) / max_abs) * 96.0))
        if dp >= 0:
            l_bar = ""
            r_bar = f"<div style='width:{w:.1f}%;height:10px;background:#DC2626;border-radius:0 999px 999px 0;'></div>"
            v_bg, v_fg, v_txt = "#FDECEC", "#B91C1C", f"+{dp:.1f}%"
        else:
            l_bar = f"<div style='width:{w:.1f}%;height:10px;background:#0E8A5F;border-radius:999px 0 0 999px;'></div>"
            r_bar = ""
            v_bg, v_fg, v_txt = "#E6F5EF", "#065F46", f"{dp:.1f}%"

        impact_rows += (
            f"<div style='display:grid;grid-template-columns:150px 1fr 68px;align-items:center;gap:10px;padding:7px 0;border-bottom:1px dashed #F1EFEA;'>"
            f"<div style='font-size:13px;font-weight:600;color:#18221E;'>{html.escape(lbl)}</div>"
            f"<div style='display:flex;align-items:center;height:20px;background:#F6F4EE;border-radius:8px;padding:0 4px;'>"
            f"<div style='flex:1;display:flex;justify-content:flex-end;'>{l_bar}</div>"
            f"<div style='width:2px;height:14px;background:#CBD5E1;'></div>"
            f"<div style='flex:1;display:flex;justify-content:flex-start;'>{r_bar}</div>"
            f"</div>"
            f"<div style='text-align:center;font-size:12px;font-weight:700;padding:3px 6px;border-radius:999px;background:{v_bg};color:{v_fg};'>{v_txt}</div>"
            f"</div>"
        )

    # Poin Diskusi Dokter
    doc_pts = []
    if res["label"] == 1:
        doc_pts.append("Tanyakan kepada dokter apakah diperlukan uji EKG Treadmill atau Ekokardiografi (USG jantung).")
    if raw_input["ST slope"] in (2, 3) or raw_input["oldpeak"] >= 1.0:
        doc_pts.append("Minta penjelasan dokter terkait gambaran segmen ST pada hasil EKG Anda.")
    if raw_input["resting bp s"] >= 135 or raw_input["cholesterol"] >= 220 or raw_input["fasting blood sugar"] == 1:
        doc_pts.append("Diskusikan target pengendalian tekanan darah, kolesterol, dan gula darah.")
    if not doc_pts:
        doc_pts.append("Tanyakan jadwal cek kesehatan berkala (6–12 bulan sekali) serta panduan olahraga yang aman.")

    doc_html = "".join(f"<li style='margin-bottom:5px;'>{html.escape(p)}</li>" for p in doc_pts)

    dashboard_html = (
        f"<div style='font-family:Plus Jakarta Sans,Segoe UI,sans-serif;'>"
        f"<div style='background:{bg};border:1px solid {brd};border-radius:16px;padding:16px 18px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;'>"
        f"<span style='font-size:12px;font-weight:800;color:{fg};'>{badge}</span>"
        f"<span style='font-size:12px;color:#5A6760;'>Pendamping Konsultasi Dokter</span>"
        f"</div>"
        f"<div style='font-size:22px;font-weight:800;color:{fg};margin:6px 0 4px 0;'>{title_txt} ({prob_pct:.1f}%)</div>"
        f"<div style='height:10px;background:#FFFFFF;border-radius:999px;overflow:hidden;border:1px solid {brd};margin:8px 0;'>"
        f"<div style='width:{prob_pct:.1f}%;height:100%;background:{fg};'></div></div>"
        f"<div style='font-size:13.5px;color:#1F2937;line-height:1.5;'>{advice}</div>"
        f"</div>"
        f"<div style='background:#FFFFFF;border:1px solid #E6E0D4;border-radius:16px;padding:14px 18px;margin-top:12px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
        f"<span style='font-size:11.5px;font-weight:800;color:#5A6760;text-transform:uppercase;'>Faktor yang Mempengaruhi Risiko Anda</span>"
        f"<span style='font-size:11.5px;color:#5A6760;'>🔴 Menaikkan · 🟢 Menjaga sehat</span>"
        f"</div>"
        f"{impact_rows}"
        f"</div>"
        f"<div style='background:#FFFFFF;border:1px solid #E6E0D4;border-radius:16px;padding:14px 18px;margin-top:12px;'>"
        f"<div style='font-size:11.5px;font-weight:800;color:#5A6760;text-transform:uppercase;margin-bottom:6px;'>Hal yang Dapat Anda Diskusikan dengan Dokter</div>"
        f"<ul style='margin:0;padding-left:18px;font-size:13.5px;color:#18221E;line-height:1.55;'>{doc_html}</ul>"
        f"</div>"
        f"</div>"
    )

    prob_dict = {
        "Risiko Penyakit Jantung": float(res["prob_sakit"]),
        "Jantung Sehat / Risiko Rendah": float(res["prob_sehat"]),
    }
    return prob_dict, dashboard_html


def _preset_tuple(d: dict):
    vals = (
        int(d["age"]),
        SEX_REV[int(d["sex"])],
        CP_REV[int(d["chest pain type"])],
        int(d["resting bp s"]),
        int(d["cholesterol"]),
        FBS_REV[int(d["fasting blood sugar"])],
        ECG_REV[int(d["resting ecg"])],
        int(d["max heart rate"]),
        ANGINA_REV[int(d["exercise angina"])],
        round(float(d["oldpeak"]), 1),
        SLOPE_REV[int(d["ST slope"])],
    )
    prob_dict, dash_html = run_screening(*vals)
    return (*vals, prob_dict, dash_html)


def load_preset_healthy():
    return _preset_tuple({"age": 36, "sex": 0, "chest pain type": 2, "resting bp s": 116, "cholesterol": 186, "fasting blood sugar": 0, "resting ecg": 0, "max heart rate": 174, "exercise angina": 0, "oldpeak": 0.0, "ST slope": 1})


def load_preset_waspada():
    return _preset_tuple({"age": 49, "sex": 0, "chest pain type": 3, "resting bp s": 160, "cholesterol": 242, "fasting blood sugar": 0, "resting ecg": 0, "max heart rate": 152, "exercise angina": 0, "oldpeak": 1.0, "ST slope": 2})


def load_preset_silent():
    return _preset_tuple({"age": 51, "sex": 1, "chest pain type": 4, "resting bp s": 138, "cholesterol": 228, "fasting blood sugar": 0, "resting ecg": 0, "max heart rate": 112, "exercise angina": 1, "oldpeak": 1.5, "ST slope": 2})


def load_preset_high():
    return _preset_tuple({"age": 58, "sex": 1, "chest pain type": 4, "resting bp s": 152, "cholesterol": 278, "fasting blood sugar": 1, "resting ecg": 1, "max heart rate": 118, "exercise angina": 1, "oldpeak": 2.4, "ST slope": 2})


def build_app() -> gr.Blocks:
    try:
        meta = get_model_metadata()
        rec_pct = meta.get("best_metrics", {}).get("Recall", 0.9706) * 100.0
    except Exception:
        rec_pct = 97.1

    with gr.Blocks(title="CardioCDSS — Cek Risiko Jantung Anda") as demo:
        gr.HTML(
            f"""
            <div style="background:linear-gradient(135deg,#0B6E4B,#0E8A5F);color:#FFFFFF;border-radius:18px;padding:18px 22px;margin-bottom:8px;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                <div style="font-size:21px;font-weight:800;">♥ Cek Risiko Penyakit Jantung Anda</div>
                <span style="background:rgba(255,255,255,0.18);padding:4px 12px;border-radius:999px;font-size:12.5px;">Akurasi Deteksi Dini {rec_pct:.1f}% · Pendamping Konsultasi Dokter</span>
              </div>
              <div style="font-size:13.5px;opacity:0.92;margin-top:6px;">
                Masukkan hasil pemeriksaan atau keluhan Anda untuk memahami tingkat risiko jantung dan menyiapkan diskusi bersama dokter.
              </div>
            </div>
            """
        )

        with gr.Row():
            btn_p1 = gr.Button("🟢 Contoh Kondisi Bugar", size="sm")
            btn_p2 = gr.Button("🟡 Contoh Tensi & Kolesterol Tinggi", size="sm")
            btn_p3 = gr.Button("🟠 Contoh Mudah Sesak Tanpa Nyeri", size="sm")
            btn_p4 = gr.Button("🔴 Contoh Keluhan & EKG Menurun", size="sm")

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Group():
                    gr.Markdown("#### 1 · Data Diri & Keluhan Dada")
                    with gr.Row():
                        age = gr.Slider(20, 90, value=49, step=1, label="Usia Anda (tahun)")
                        sex_label = gr.Dropdown(list(SEX_MAP.keys()), value="Perempuan", label="Jenis Kelamin")
                    cp_label = gr.Dropdown(
                        list(CP_MAP.keys()),
                        value="Nyeri bukan dari jantung (otot / lambung)",
                        label="Keluhan yang Dirasakan di Area Dada",
                    )
                    angina_label = gr.Radio(
                        list(ANGINA_MAP.keys()),
                        value="Tidak",
                        label="Nyeri / Sesak Berat Saat Olahraga atau Naik Tangga",
                    )

                with gr.Group():
                    gr.Markdown("#### 2 · Tekanan Darah, Kolesterol & Gula Darah")
                    with gr.Row():
                        resting_bp = gr.Slider(0, 220, value=160, step=1, label="Tekanan Darah Sistolik (mmHg)")
                        cholesterol = gr.Slider(0, 620, value=242, step=1, label="Kolesterol Total (mg/dL)")
                    fbs_label = gr.Radio(
                        list(FBS_MAP.keys()),
                        value="Normal (≤ 120 mg/dL)",
                        label="Gula Darah Puasa",
                    )

                with gr.Group():
                    gr.Markdown("#### 3 · Detak Jantung & Catatan EKG")
                    with gr.Row():
                        max_hr = gr.Slider(60, 210, value=152, step=1, label="Detak Jantung Saat Beraktivitas (bpm)")
                        oldpeak = gr.Slider(-3.0, 6.5, value=1.0, step=0.1, label="Penurunan Segmen ST / Oldpeak (mm)")
                    with gr.Row():
                        ecg_label = gr.Dropdown(list(ECG_MAP.keys()), value="Normal / Belum pernah EKG", label="Hasil EKG Istirahat")
                        slope_label = gr.Dropdown(list(SLOPE_MAP.keys()), value="Mendatar (Flat)", label="Arah Segmen ST")

                btn_run = gr.Button("🔍 Lihat Evaluasi Risiko Saya", variant="primary")

            with gr.Column(scale=6):
                summary_html = gr.HTML(label="Hasil Evaluasi Anda")
                prob_out = gr.Label(label="Perbandingan Kemungkinan", num_top_classes=2)

        all_inputs = [
            age, sex_label, cp_label, resting_bp, cholesterol, fbs_label,
            ecg_label, max_hr, angina_label, oldpeak, slope_label,
        ]
        all_outputs = [prob_out, summary_html]
        preset_outputs = [*all_inputs, *all_outputs]

        demo.load(fn=run_screening, inputs=all_inputs, outputs=all_outputs)
        btn_run.click(fn=run_screening, inputs=all_inputs, outputs=all_outputs)

        for ctrl in [sex_label, cp_label, fbs_label, ecg_label, angina_label, slope_label]:
            ctrl.change(fn=run_screening, inputs=all_inputs, outputs=all_outputs)
        for sld in [age, resting_bp, cholesterol, max_hr, oldpeak]:
            sld.release(fn=run_screening, inputs=all_inputs, outputs=all_outputs)

        btn_p1.click(fn=load_preset_healthy, outputs=preset_outputs)
        btn_p2.click(fn=load_preset_waspada, outputs=preset_outputs)
        btn_p3.click(fn=load_preset_silent, outputs=preset_outputs)
        btn_p4.click(fn=load_preset_high, outputs=preset_outputs)

        gr.Markdown(
            "---\nCatatan Penting: Hasil evaluasi ini berfungsi sebagai alat bantu pendamping konsultasi "
            "dan **bukan pengganti diagnosis resmi dokter**.  \n"
            "© 2026 Muhammad Syafiq Al Fajri (`A11.2024.15698`) — Universitas Dian Nuswantoro Semarang"
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
