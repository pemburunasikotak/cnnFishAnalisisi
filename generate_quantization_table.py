import os
import matplotlib.pyplot as plt

# Data Tabel Kuantisasi
headers = [
    "Konfigurasi\nmodel",
    "Accuracy\n(%)",
    "Latency\n(ms)",
    "Model\nsize (MB)",
    "Estimasi\nFPS",
    "Penurunan accuracy\n(poin persentase)",
    "Reduksi\nukuran (%)"
]

rows = [
    ["MobileNetV2\nFloat32", "95,83", "42", "9,2", "23,81", "0,00", "0,00"],
    ["MobileNetV2\nFloat16", "95,83", "40", "4,8", "25,00", "0,00", "47,83"],
    ["MobileNetV2\nINT8", "94,44", "31", "2,6", "32,26", "1,39", "71,74"]
]

fig, ax = plt.subplots(figsize=(11, 2.8), dpi=300)
ax.axis('off')
ax.axis('tight')

# Custom column widths to give longer headers more space
col_widths = [0.17, 0.11, 0.10, 0.11, 0.11, 0.25, 0.15]

# Render Table
tbl = ax.table(
    cellText=rows,
    colLabels=headers,
    colWidths=col_widths,
    loc='center',
    cellLoc='center'
)

# Styling
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.0, 2.2)


for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor('black')
    cell.set_linewidth(1.0)
    if r == 0:
        cell.set_facecolor('#F0F4F8')
        cell.set_text_props(weight='bold', color='#1A202C')
    else:
        if c == 0:
            cell.set_text_props(weight='bold', ha='left')
        else:
            cell.set_text_props(ha='center')
        cell.set_facecolor('white')

os.makedirs('hasil', exist_ok=True)
output_path = os.path.join('hasil', 'tabel_kuantisasi.png')
plt.savefig(output_path, bbox_inches='tight', dpi=300)
plt.close()

print(f"Gambar tabel kuantisasi berhasil disimpan ke '{output_path}'")
