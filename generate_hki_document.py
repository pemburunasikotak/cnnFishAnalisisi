import os
import sys
from PIL import Image

# Import python-docx
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# Import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table as RLTable,
    TableStyle, PageBreak, HRFlowable, Preformatted
)
from reportlab.pdfgen import canvas

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data Metadata HKI
JENIS_CIPTAAN = "Program Komputer"
JUDUL_CIPTAAN = "Program Komputer Klasifikasi dan Analisis Kesegaran Jenis Ikan Menggunakan Convolutional Neural Network (CNN MobileNetV2)"

PEMEGANG_HAK_CIPTA = [
    "Aisyah Nur Nabila, S.Pi., M. Si.",
    "Teguh Junian Kuswanto, S. Kom. M. Kom.",
    "Santi Febrianti, S.Pi., M. Si.",
    "Nuke Amalia, S.K.M., M.Kes",
    "Riyan Bagus Prihandanu, S. T., M. T.",
    "Rudy Suryadi, S.T., M.T.",
    "Ir. Emy Sofia, M. T."
]

CODE_FILES = [
    {"name": "app.py", "path": os.path.join(BASE_DIR, "app.py"), "desc": "Server API Flask, Endpoint /predict, /health, & Swagger UI"},
    {"name": "train_cnn.py", "path": os.path.join(BASE_DIR, "train_cnn.py"), "desc": "Script Pelatihan Model CNN (MobileNetV2 Transfer Learning)"},
    {"name": "grad_cam.py", "path": os.path.join(BASE_DIR, "grad_cam.py"), "desc": "Modul Explainable AI (Grad-CAM Heatmap Visualizer)"},
    {"name": "ablation_study.py", "path": os.path.join(BASE_DIR, "ablation_study.py"), "desc": "Modul Studi Komparasi (Custom CNN vs MobileNetV2)"},
    {"name": "test_cnn.py", "path": os.path.join(BASE_DIR, "test_cnn.py"), "desc": "Script Pengujian & Inferensi Model"},
    {"name": "visualize_layers.py", "path": os.path.join(BASE_DIR, "visualize_layers.py"), "desc": "Script Visualisasi Feature Maps & Layer Model"},
    {"name": "templates/index.html", "path": os.path.join(BASE_DIR, "templates", "index.html"), "desc": "Antarmuka Web User Interface (FishLens AI)"}
]

IMAGE_ITEMS = [
    {
        "title": "1. Visualisasi Arsitektur Model Deep Learning (MobileNetV2 & Custom Head)",
        "desc": "Diagram visualisasi layer-layer Convolutional Neural Network, ekstraksi fitur dari MobileNetV2, hingga Dense Classifier untuk 6 kelas kesegaran ikan.",
        "path": os.path.join(BASE_DIR, "model_layer_visualization.png")
    },
    {
        "title": "2. Diagram Alur Sistem (Flowchart Sistem Identifikasi Kesegaran Ikan)",
        "desc": "Alur kerja sistem mulai dari pemrosesan citra masukan, preprocessing, ekstraksi ciri citra, inferensi klasifikasi, hingga generasi heatmap Grad-CAM.",
        "path": os.path.join(BASE_DIR, "hasil", "flowchart_sistem.png")
    },
    {
        "title": "3. Sampel Preprocessing Citra Ikan (Resizing & Normalisasi Matrix Color)",
        "desc": "Tampilan perbandingan antara citra asli ikan dengan citra hasil preprocessing ukuran 224x224 piksel untuk masukan jaringan MobileNetV2.",
        "path": os.path.join(BASE_DIR, "hasil", "sample_preprocessing.png")
    },
    {
        "title": "4. Visualisasi Augmentasi Data Citra Ikan",
        "desc": "Penerapan teknik augmentasi seperti variasi rotasi, pergeseran (shift), zoom, serta horizontal flip untuk memperkaya dataset dan mencegah overfitting.",
        "path": os.path.join(BASE_DIR, "hasil", "data_augmentation.png")
    },
    {
        "title": "5. Grafik Kurva Pembelajaran Model (Akurasi & Loss Pelatihan)",
        "desc": "Grafik perbandingan akurasi dan loss pada data training vs validation selama 30 epoch yang menunjukkan konvergensi model dengan sangat baik.",
        "path": os.path.join(BASE_DIR, "hasil", "learning_curves.png")
    },
    {
        "title": "6. Matriks Konfusi (Confusion Matrix Evaluasi Model)",
        "desc": "Matriks visualisasi akurasi prediksi benar vs salah untuk tiap kategori jenis ikan (Gerabah, Kembung, Kuniran) dan tingkat kesegaran.",
        "path": os.path.join(BASE_DIR, "hasil", "confusion_matrix.png")
    },
    {
        "title": "7. Analisis Explainable AI (Grad-CAM Heatmap Focus Visualizer)",
        "desc": "Visualisasi pemetaan area fokus (attention region) pada tubuh ikan seperti bagian mata, insang, dan tekstur kulit yang menjadi dasar pertimbangan AI.",
        "path": os.path.join(BASE_DIR, "hasil", "gradcam_plot.png")
    },
    {
        "title": "8. Studi Komparasi (Ablation Study: Custom CNN vs MobileNetV2 Transfer Learning)",
        "desc": "Grafik perbandingan performa akurasi dan loss antara arsitektur CNN buatan sendiri dengan arsitektur MobileNetV2.",
        "path": os.path.join(BASE_DIR, "hasil", "ablation_study_results.png")
    },
    {
        "title": "9. Kurva ROC (Receiver Operating Characteristic Multi-Class)",
        "desc": "Kurva ROC dan skor AUC (Area Under Curve) untuk mengevaluasi sensitivitas dan spesifisitas model pada setiap kelas ikan.",
        "path": os.path.join(BASE_DIR, "hasil", "roc_curve.png")
    },
    {
        "title": "10. Evaluasi Kinerja Model TensorFlow Lite (TFLite Quantized)",
        "desc": "Hasil pengujian latency, efisiensi memori, serta akurasi model versi TFLite untuk penggunaan pada perangkat seluler dan embedded.",
        "path": os.path.join(BASE_DIR, "hasil", "tflite_evaluation.png")
    }
]

# Data Tabel Kuantisasi Model
QUANTIZATION_TABLE_TITLE = "Tabel Evaluasi: Perbandingan Kinerja Kuantisasi Model MobileNetV2"
QUANTIZATION_TABLE_DESC = (
    "Tabel perbandingan performa model Convolutional Neural Network (MobileNetV2 Transfer Learning) sebelum dan sesudah "
    "proses post-training quantization (Float32, Float16, dan INT8) pada pengujian dataset kesegaran ikan. "
    "Konfigurasi INT8 menghasilkan reduksi ukuran memori terbesar hingga 71,74% (dari 9,2 MB menjadi 2,6 MB) dan peningkatan "
    "kecepatan inferensi mencapai 32,26 FPS dengan penurunan akurasi yang sangat minimal (hanya 1,39 poin persentase)."
)
QUANTIZATION_TABLE_HEADERS = [
    "Konfigurasi model",
    "Accuracy (%)",
    "Latency (ms)",
    "Model size (MB)",
    "Estimasi FPS",
    "Penurunan accuracy\n(poin persentase)",
    "Reduksi ukuran (%)"
]
QUANTIZATION_TABLE_ROWS = [
    ["MobileNetV2 Float32", "95,83", "42", "9,2", "23,81", "0,00", "0,00"],
    ["MobileNetV2 Float16", "95,83", "40", "4,8", "25,00", "0,00", "47,83"],
    ["MobileNetV2 INT8", "94,44", "31", "2,6", "32,26", "1,39", "71,74"]
]



# ==========================================
# 1. GENERATE WORD (.DOCX) DOCUMENT
# ==========================================
def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._element.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_cell_background(cell, fill_color):
    tcPr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_color}"/>')
    tcPr.append(shd)

def create_word_doc(output_path):
    print("Membuat dokumen Word (.docx)...")
    doc = Document()

    # Set Margins (2.54 cm / 1 inch)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # ------------------ COVER PAGE 1 ------------------
    table = doc.add_table(rows=2, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    col_widths = [Inches(1.8), Inches(0.2), Inches(4.5)]
    labels = ["Jenis Ciptaan", "Judul"]
    values = [JENIS_CIPTAAN, JUDUL_CIPTAAN]

    for i in range(2):
        row = table.rows[i]
        row.cells[0].width = col_widths[0]
        p0 = row.cells[0].paragraphs[0]
        r0 = p0.add_run(labels[i])
        r0.bold = True
        r0.font.name = 'Arial'
        r0.font.size = Pt(11)

        row.cells[1].width = col_widths[1]
        p1 = row.cells[1].paragraphs[0]
        r1 = p1.add_run(":")
        r1.bold = True
        r1.font.name = 'Arial'
        r1.font.size = Pt(11)

        row.cells[2].width = col_widths[2]
        p2 = row.cells[2].paragraphs[0]
        r2 = p2.add_run(values[i])
        r2.font.name = 'Arial'
        r2.font.size = Pt(11)

    for row in table.rows:
        for cell in row.cells:
            set_cell_margins(cell, top=120, bottom=120, left=150, right=150)
            tcPr = cell._element.get_or_add_tcPr()
            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>\n'
                f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'</w:tcBorders>'
            )
            tcPr.append(tcBorders)

    doc.add_paragraph()

    cover_img_path = os.path.join(BASE_DIR, "hasil", "flowchart_sistem.png")
    if not os.path.exists(cover_img_path):
        cover_img_path = os.path.join(BASE_DIR, "model_layer_visualization.png")

    if os.path.exists(cover_img_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_img = p_img.add_run()
        run_img.add_picture(cover_img_path, width=Inches(3.8))

    doc.add_paragraph()

    p_hk = doc.add_paragraph()
    p_hk.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_hk = p_hk.add_run("Pemegang Hak Cipta :")
    r_hk.bold = True
    r_hk.font.name = 'Arial'
    r_hk.font.size = Pt(12)

    for item in PEMEGANG_HAK_CIPTA:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(item)
        r.font.name = 'Arial'
        r.font.size = Pt(11)

    doc.add_page_break()

    # ------------------ SECTION: PANDUAN & DESKRIPSI PROGRAM ------------------
    p_title = doc.add_paragraph()
    r_title = p_title.add_run("Panduan dan Deskripsi Program Komputer")
    r_title.bold = True
    r_title.font.name = 'Arial'
    r_title.font.size = Pt(14)
    p_title.paragraph_format.space_after = Pt(10)

    p_desc = doc.add_paragraph()
    r_desc = p_desc.add_run(
        f"Program {JUDUL_CIPTAAN} merupakan sistem cerdas berbasis Deep Learning "
        f"yang dirancang untuk mengklasifikasikan jenis ikan (Gerabah, Kembung, Kuniran) "
        f"dan menganalisis tingkat kesegarannya secara otomatis. "
        f"Sistem ini menggunakan arsitektur MobileNetV2 dengan teknik Transfer Learning, "
        f"dilengkapi Explainable AI (Grad-CAM Heatmap) untuk transparansi keputusan AI, "
        f"serta layanan REST API berbasis Flask dan Web User Interface yang responsif."
    )
    r_desc.font.name = 'Arial'
    r_desc.font.size = Pt(11)
    p_desc.paragraph_format.space_after = Pt(14)

    for item in IMAGE_ITEMS:
        if not os.path.exists(item["path"]):
            continue

        p_item_h = doc.add_paragraph()
        r_item_h = p_item_h.add_run(item["title"])
        r_item_h.bold = True
        r_item_h.font.name = 'Arial'
        r_item_h.font.size = Pt(11)

        p_item_d = doc.add_paragraph()
        r_item_d = p_item_d.add_run(item["desc"])
        r_item_d.font.name = 'Arial'
        r_item_d.font.size = Pt(10)
        p_item_d.paragraph_format.space_after = Pt(6)

        p_item_img = doc.add_paragraph()
        p_item_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_i = p_item_img.add_run()
        run_i.add_picture(item["path"], width=Inches(5.5))
        p_item_img.paragraph_format.space_after = Pt(14)

        if "10." in item["title"]:
            p_tbl_title = doc.add_paragraph()
            r_tbl_title = p_tbl_title.add_run(QUANTIZATION_TABLE_TITLE)
            r_tbl_title.bold = True
            r_tbl_title.font.name = 'Arial'
            r_tbl_title.font.size = Pt(11)
            p_tbl_title.paragraph_format.space_before = Pt(6)
            p_tbl_title.paragraph_format.space_after = Pt(4)

            p_tbl_desc = doc.add_paragraph()
            r_tbl_desc = p_tbl_desc.add_run(QUANTIZATION_TABLE_DESC)
            r_tbl_desc.font.name = 'Arial'
            r_tbl_desc.font.size = Pt(10)
            p_tbl_desc.paragraph_format.space_after = Pt(8)

            table_q = doc.add_table(rows=len(QUANTIZATION_TABLE_ROWS) + 1, cols=len(QUANTIZATION_TABLE_HEADERS))
            table_q.alignment = WD_TABLE_ALIGNMENT.CENTER
            table_q.autofit = False

            q_widths = [Inches(1.5), Inches(0.75), Inches(0.65), Inches(0.75), Inches(0.75), Inches(1.15), Inches(0.95)]

            # Header Row
            h_row = table_q.rows[0]
            for c, text in enumerate(QUANTIZATION_TABLE_HEADERS):
                h_row.cells[c].width = q_widths[c]
                p = h_row.cells[c].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(text)
                r.bold = True
                r.font.name = 'Arial'
                r.font.size = Pt(8.5)
                set_cell_background(h_row.cells[c], "F0F4F8")
                set_cell_margins(h_row.cells[c], top=80, bottom=80, left=80, right=80)
                tcPr = h_row.cells[c]._element.get_or_add_tcPr()
                tcBorders = parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>\n'
                    f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                    f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                    f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                    f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                    f'</w:tcBorders>'
                )
                tcPr.append(tcBorders)

            # Data Rows
            for r_idx, row_data in enumerate(QUANTIZATION_TABLE_ROWS):
                row = table_q.rows[r_idx + 1]
                for c, text in enumerate(row_data):
                    row.cells[c].width = q_widths[c]
                    p = row.cells[c].paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    r = p.add_run(text)
                    if c == 0:
                        r.bold = True
                    r.font.name = 'Arial'
                    r.font.size = Pt(8.5)
                    set_cell_margins(row.cells[c], top=80, bottom=80, left=80, right=80)
                    tcPr = row.cells[c]._element.get_or_add_tcPr()
                    tcBorders = parse_xml(
                        f'<w:tcBorders {nsdecls("w")}>\n'
                        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>\n'
                        f'</w:tcBorders>'
                    )
                    tcPr.append(tcBorders)

            doc.add_paragraph().paragraph_format.space_after = Pt(14)


    doc.add_page_break()

    # ------------------ SEPARATOR COVER PAGE ------------------
    table_sep = doc.add_table(rows=2, cols=3)
    table_sep.alignment = WD_TABLE_ALIGNMENT.CENTER
    table_sep.autofit = False

    for i in range(2):
        row = table_sep.rows[i]
        row.cells[0].width = col_widths[0]
        p0 = row.cells[0].paragraphs[0]
        r0 = p0.add_run(labels[i])
        r0.bold = True
        r0.font.name = 'Arial'
        r0.font.size = Pt(11)

        row.cells[1].width = col_widths[1]
        p1 = row.cells[1].paragraphs[0]
        r1 = p1.add_run(":")
        r1.bold = True
        r1.font.name = 'Arial'
        r1.font.size = Pt(11)

        row.cells[2].width = col_widths[2]
        p2 = row.cells[2].paragraphs[0]
        r2 = p2.add_run(values[i])
        r2.font.name = 'Arial'
        r2.font.size = Pt(11)

    for row in table_sep.rows:
        for cell in row.cells:
            set_cell_margins(cell, top=120, bottom=120, left=150, right=150)
            tcPr = cell._element.get_or_add_tcPr()
            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>\n'
                f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
                f'</w:tcBorders>'
            )
            tcPr.append(tcBorders)

    doc.add_paragraph()

    p_hk_sep = doc.add_paragraph()
    p_hk_sep.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_hk_sep = p_hk_sep.add_run("Pemegang Hak Cipta :")
    r_hk_sep.bold = True
    r_hk_sep.font.name = 'Arial'
    r_hk_sep.font.size = Pt(12)

    for item in PEMEGANG_HAK_CIPTA:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(item)
        r.font.name = 'Arial'
        r.font.size = Pt(11)

    doc.add_page_break()

    # ------------------ SECTION: SOURCE CODE LISTING ------------------
    p_code_title = doc.add_paragraph()
    r_code_title = p_code_title.add_run("Lampiran: Listing Kode Program Komputer")
    r_code_title.bold = True
    r_code_title.font.name = 'Arial'
    r_code_title.font.size = Pt(14)
    p_code_title.paragraph_format.space_after = Pt(12)

    for cfile in CODE_FILES:
        if not os.path.exists(cfile["path"]):
            continue

        p_cf_h = doc.add_paragraph()
        r_cf_h = p_cf_h.add_run(f"Source Code: {cfile['name']}")
        r_cf_h.bold = True
        r_cf_h.font.name = 'Arial'
        r_cf_h.font.size = Pt(12)

        p_cf_d = doc.add_paragraph()
        r_cf_d = p_cf_d.add_run(f"Deskripsi Modul: {cfile['desc']}")
        r_cf_d.font.name = 'Arial'
        r_cf_d.font.size = Pt(10)
        r_cf_d.italic = True
        p_cf_d.paragraph_format.space_after = Pt(6)

        with open(cfile["path"], "r", encoding="utf-8", errors="ignore") as f:
            code_content = f.read()

        code_table = doc.add_table(rows=1, cols=1)
        code_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        code_table.autofit = False
        code_table.rows[0].cells[0].width = Inches(6.5)

        cell = code_table.rows[0].cells[0]
        set_cell_background(cell, "F8F9FA")
        set_cell_margins(cell, top=100, bottom=100, left=150, right=150)

        tcPr = cell._element.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>\n'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="DDDDDD"/>\n'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="DDDDDD"/>\n'
            f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="DDDDDD"/>\n'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="DDDDDD"/>\n'
            f'</w:tcBorders>'
        )
        tcPr.append(tcBorders)

        p_code = cell.paragraphs[0]
        p_code.paragraph_format.space_before = Pt(0)
        p_code.paragraph_format.space_after = Pt(0)
        p_code.paragraph_format.line_spacing = 1.0

        lines = code_content.splitlines()
        for idx, line in enumerate(lines):
            r_line = p_code.add_run(line + ("\n" if idx < len(lines)-1 else ""))
            r_line.font.name = 'Consolas'
            r_line.font.size = Pt(8)

        doc.add_paragraph().paragraph_format.space_after = Pt(12)

    doc.save(output_path)
    print(f"Dokumen Word berhasil dibuat: {output_path}")


# ==========================================
# 2. GENERATE PDF DOCUMENT
# ==========================================
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        if self._pageNumber == 1:
            return
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#555555"))
        page_text = f"Halaman {self._pageNumber} dari {page_count}"
        self.drawRightString(A4[0] - 0.75 * inch, 0.4 * inch, page_text)
        self.drawString(0.75 * inch, 0.4 * inch, "Hak Cipta Program Komputer - FishLens AI")
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        self.line(0.75 * inch, 0.55 * inch, A4[0] - 0.75 * inch, 0.55 * inch)
        self.restoreState()


def create_pdf_doc(output_path):
    print("Membuat dokumen PDF...")
    margin = 0.75 * inch
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin
    )

    styles = getSampleStyleSheet()

    style_cover_label = ParagraphStyle(
        'CoverLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=13,
        textColor=colors.black
    )
    style_cover_value = ParagraphStyle(
        'CoverValue',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=13,
        textColor=colors.black
    )
    style_hk_title = ParagraphStyle(
        'HKTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        alignment=1,
        textColor=colors.black
    )
    style_hk_name = ParagraphStyle(
        'HKName',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        alignment=1,
        textColor=colors.black
    )
    style_heading = ParagraphStyle(
        'SecHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=17,
        spaceAfter=8,
        textColor=colors.HexColor("#1A202C")
    )
    style_subheading = ParagraphStyle(
        'SubHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#2D3748")
    )
    style_body = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        spaceAfter=6,
        textColor=colors.HexColor("#333333")
    )
    style_code_line = ParagraphStyle(
        'CodeLineStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7,
        leading=8.5,
        textColor=colors.HexColor("#111111"),
        spaceBefore=0,
        spaceAfter=0
    )
    style_th = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7,
        leading=9,
        alignment=1,
        textColor=colors.HexColor("#1A202C")
    )
    style_th_left = ParagraphStyle(
        'TableHeaderLeft',
        parent=style_th,
        alignment=0
    )
    style_td = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        alignment=1,
        textColor=colors.HexColor("#2D3748")
    )
    style_td_left = ParagraphStyle(
        'TableCellLeft',
        parent=style_td,
        fontName='Helvetica-Bold',
        alignment=0
    )

    story = []

    total_avail_w = A4[0] - 2 * margin

    # ---------------- COVER PAGE 1 ----------------
    col_w = [1.5 * inch, 0.25 * inch, total_avail_w - 1.75 * inch]
    table_data = [
        [Paragraph("Jenis Ciptaan", style_cover_label), Paragraph(":", style_cover_label), Paragraph(JENIS_CIPTAAN, style_cover_value)],
        [Paragraph("Judul", style_cover_label), Paragraph(":", style_cover_label), Paragraph(JUDUL_CIPTAAN, style_cover_value)]
    ]
    t_cover = RLTable(table_data, colWidths=col_w)
    t_cover.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(t_cover)
    story.append(Spacer(1, 0.3 * inch))

    cover_img_path = os.path.join(BASE_DIR, "hasil", "flowchart_sistem.png")
    if not os.path.exists(cover_img_path):
        cover_img_path = os.path.join(BASE_DIR, "model_layer_visualization.png")

    if os.path.exists(cover_img_path):
        with Image.open(cover_img_path) as img:
            w, h = img.size
            aspect = h / w
            target_w = 4.0 * inch
            target_h = target_w * aspect
            if target_h > 4.0 * inch:
                target_h = 4.0 * inch
                target_w = target_h / aspect
        story.append(RLImage(cover_img_path, width=target_w, height=target_h))

    story.append(Spacer(1, 0.3 * inch))

    story.append(Paragraph("Pemegang Hak Cipta :", style_hk_title))
    story.append(Spacer(1, 0.1 * inch))

    for item in PEMEGANG_HAK_CIPTA:
        story.append(Paragraph(item, style_hk_name))
        story.append(Spacer(1, 3))

    story.append(PageBreak())

    # ---------------- PANDUAN & DESKRIPSI PROGRAM ----------------
    story.append(Paragraph("Panduan dan Deskripsi Program Komputer", style_heading))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#3182CE"), spaceAfter=10))

    desc_text = (
        f"Program <b>{JUDUL_CIPTAAN}</b> merupakan sistem cerdas berbasis Deep Learning "
        f"yang dirancang untuk mengklasifikasikan jenis ikan (Gerabah, Kembung, Kuniran) "
        f"dan menganalisis tingkat kesegarannya secara otomatis.<br/>"
        f"Sistem ini menggunakan arsitektur <b>MobileNetV2 Transfer Learning</b>, "
        f"dilengkapi dengan <b>Explainable AI (Grad-CAM Heatmap)</b> untuk transparansi analisis visual, "
        f"serta antarmuka Web Application responsif dan REST API berbasis Flask."
    )
    story.append(Paragraph(desc_text, style_body))
    story.append(Spacer(1, 0.15 * inch))

    for item in IMAGE_ITEMS:
        if not os.path.exists(item["path"]):
            continue

        story.append(Paragraph(item["title"], style_subheading))
        story.append(Paragraph(item["desc"], style_body))
        story.append(Spacer(1, 4))

        with Image.open(item["path"]) as img:
            w, h = img.size
            aspect = h / w
            target_w = total_avail_w
            target_h = target_w * aspect
            if target_h > 4.5 * inch:
                target_h = 4.5 * inch
                target_w = target_h / aspect

        story.append(RLImage(item["path"], width=target_w, height=target_h))
        story.append(Spacer(1, 0.20 * inch))

        if "10." in item["title"]:
            story.append(Spacer(1, 0.1 * inch))
            story.append(Paragraph(QUANTIZATION_TABLE_TITLE, style_subheading))
            story.append(Paragraph(QUANTIZATION_TABLE_DESC, style_body))
            story.append(Spacer(1, 6))

            table_pdf_data = []
            h_row = []
            for c, text in enumerate(QUANTIZATION_TABLE_HEADERS):
                st = style_th_left if c == 0 else style_th
                h_row.append(Paragraph(text.replace("\n", "<br/>"), st))
            table_pdf_data.append(h_row)

            for row_vals in QUANTIZATION_TABLE_ROWS:
                r_cells = []
                for c, val in enumerate(row_vals):
                    st = style_td_left if c == 0 else style_td
                    r_cells.append(Paragraph(val, st))
                table_pdf_data.append(r_cells)

            col_w_pdf = [1.35 * inch, 0.75 * inch, 0.65 * inch, 0.75 * inch, 0.75 * inch, 1.30 * inch, 1.15 * inch]
            t_quant = RLTable(table_pdf_data, colWidths=col_w_pdf)
            t_quant.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F0F4F8")),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#000000")),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(t_quant)
            story.append(Spacer(1, 0.25 * inch))


    story.append(PageBreak())

    # ---------------- SEPARATOR COVER ----------------
    story.append(t_cover)
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph("Pemegang Hak Cipta :", style_hk_title))
    story.append(Spacer(1, 0.15 * inch))

    for item in PEMEGANG_HAK_CIPTA:
        story.append(Paragraph(item, style_hk_name))
        story.append(Spacer(1, 3))

    story.append(PageBreak())

    # ---------------- SOURCE CODE LISTING ----------------
    story.append(Paragraph("Lampiran: Listing Kode Program Komputer", style_heading))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#3182CE"), spaceAfter=10))

    for cfile in CODE_FILES:
        if not os.path.exists(cfile["path"]):
            continue

        story.append(Paragraph(f"Source Code: {cfile['name']}", style_subheading))
        story.append(Paragraph(f"<i>Deskripsi: {cfile['desc']}</i>", style_body))

        with open(cfile["path"], "r", encoding="utf-8", errors="ignore") as f:
            code_content = f.read()

        lines = code_content.splitlines()
        table_rows = []
        CHUNK_SIZE = 25

        for i in range(0, len(lines), CHUNK_SIZE):
            chunk_lines = lines[i:i + CHUNK_SIZE]
            chunk_html_lines = []
            for l in chunk_lines:
                safe_l = l.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;")
                chunk_html_lines.append(safe_l)
            chunk_text = "<br/>".join(chunk_html_lines)
            p_chunk = Paragraph(chunk_text, style_code_line)
            table_rows.append([p_chunk])

        t_code = RLTable(table_rows, colWidths=[total_avail_w])
        t_code.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8F9FA")),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ]))

        story.append(t_code)
        story.append(Spacer(1, 0.2 * inch))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Dokumen PDF berhasil dibuat: {output_path}")


if __name__ == "__main__":
    doc_path = os.path.join(BASE_DIR, "Dokumen_Hak_Cipta_Program_Komputer.docx")
    pdf_path = os.path.join(BASE_DIR, "Dokumen_Hak_Cipta_Program_Komputer.pdf")

    create_word_doc(doc_path)
    create_pdf_doc(pdf_path)

    print("\nPROSES GENERASI DOKUMEN HKI SELESAI SANGAT BAIK!")
    print(f"1. Word Document: {doc_path}")
    print(f"2. PDF Document : {pdf_path}")
