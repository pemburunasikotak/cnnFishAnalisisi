import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os

def create_layer_visualization():
    # Set resolution and figure size for 10 hidden layers
    fig, ax = plt.subplots(figsize=(16, 14), dpi=300)
    fig.patch.set_facecolor('#0f172a') # Slate 900 background
    ax.set_facecolor('#0f172a')

    # Title & Subtitle
    plt.text(0.5, 0.97, "Arsitektur Model CNN dengan 10 Hidden Layers",
             fontsize=20, fontweight='bold', color='#f8fafc', ha='center', va='center', transform=ax.transAxes)
    plt.text(0.5, 0.945, "Rincian Layer & Dimensi Tensor untuk Klasifikasi Jenis & Kesegaran Ikan",
             fontsize=13, color='#94a3b8', ha='center', va='center', transform=ax.transAxes)

    # Layer specifications (Input + 10 Hidden Layers + Output)
    layers = [
        {
            "name": "Input Layer",
            "type": "Image Input",
            "shape": "(None, 224, 224, 3)",
            "color": "#3b82f6",
            "desc": "Input foto gambar ikan (224x224x3)"
        },
        {
            "name": "Hidden Layer 1",
            "type": "GlobalAveragePooling2D",
            "shape": "(None, 1280)",
            "color": "#8b5cf6",
            "desc": "Reduksi spasial 7x7 -> Vektor 1D 1280"
        },
        {
            "name": "Hidden Layer 2",
            "type": "Dense (512 Units)",
            "shape": "(None, 512)",
            "color": "#ec4899",
            "desc": "Fully Connected Layer dengan aktivasi ReLU"
        },
        {
            "name": "Hidden Layer 3",
            "type": "BatchNormalization",
            "shape": "(None, 512)",
            "color": "#06b6d4",
            "desc": "Normalisasi batch untuk kestabilan aktivasi"
        },
        {
            "name": "Hidden Layer 4",
            "type": "Dropout (Rate = 0.4)",
            "shape": "(None, 512)",
            "color": "#f59e0b",
            "desc": "Mematikan 40% neuron acak (prevent overfitting)"
        },
        {
            "name": "Hidden Layer 5",
            "type": "Dense (256 Units)",
            "shape": "(None, 256)",
            "color": "#10b981",
            "desc": "Fully Connected Layer dengan aktivasi ReLU"
        },
        {
            "name": "Hidden Layer 6",
            "type": "BatchNormalization",
            "shape": "(None, 256)",
            "color": "#06b6d4",
            "desc": "Normalisasi batch aktivasi 256 neuron"
        },
        {
            "name": "Hidden Layer 7",
            "type": "Dropout (Rate = 0.3)",
            "shape": "(None, 256)",
            "color": "#f59e0b",
            "desc": "Mematikan 30% neuron acak"
        },
        {
            "name": "Hidden Layer 8",
            "type": "Dense (128 Units)",
            "shape": "(None, 128)",
            "color": "#a855f7",
            "desc": "Fully Connected Layer dengan aktivasi ReLU"
        },
        {
            "name": "Hidden Layer 9",
            "type": "BatchNormalization",
            "shape": "(None, 128)",
            "color": "#06b6d4",
            "desc": "Normalisasi batch aktivasi 128 neuron"
        },
        {
            "name": "Hidden Layer 10",
            "type": "Dropout (Rate = 0.2)",
            "shape": "(None, 128)",
            "color": "#f59e0b",
            "desc": "Mematikan 20% neuron acak"
        },
        {
            "name": "Output Layer",
            "type": "Dense (6 Units, Softmax)",
            "shape": "(None, 6)",
            "color": "#ef4444",
            "desc": "Probabilitas 6 Kelas Ikan & Kesegaran"
        }
    ]

    num_layers = len(layers)
    box_width = 0.82
    box_height = 0.052
    start_y = 0.90
    spacing = 0.068

    for i, layer in enumerate(layers):
        y = start_y - i * spacing

        # Arrow connector
        if i < num_layers - 1:
            next_y = start_y - (i + 1) * spacing
            ax.annotate('', xy=(0.5, next_y + box_height/2), xytext=(0.5, y - box_height/2),
                        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4",
                                        color="#64748b", lw=2, mutation_scale=12))

        # Main Layer Box
        rect = patches.FancyBboxPatch((0.5 - box_width/2, y - box_height/2), box_width, box_height,
                                      boxstyle="round,pad=0.015,rounding_size=0.015",
                                      linewidth=1.5, edgecolor=layer["color"], facecolor='#1e293b',
                                      transform=ax.transAxes)
        ax.add_patch(rect)

        # Color Accent Bar
        bar = patches.FancyBboxPatch((0.5 - box_width/2, y - box_height/2), 0.012, box_height,
                                     boxstyle="round,pad=0.0,rounding_size=0.008",
                                     linewidth=0, facecolor=layer["color"],
                                     transform=ax.transAxes)
        ax.add_patch(bar)

        # Title & Subtitle
        ax.text(0.5 - box_width/2 + 0.025, y + 0.01, layer["name"],
                fontsize=11.5, fontweight='bold', color='#f8fafc', va='center', transform=ax.transAxes)
        ax.text(0.5 - box_width/2 + 0.025, y - 0.012, f"{layer['type']} • {layer['desc']}",
                fontsize=9, color='#cbd5e1', va='center', transform=ax.transAxes)

        # Shape Output
        ax.text(0.5 + box_width/2 - 0.025, y, f"Output Shape: {layer['shape']}",
                fontsize=10.5, fontweight='bold', color=layer["color"], ha='right', va='center', transform=ax.transAxes)

    # Footer Info
    footer_rect = patches.FancyBboxPatch((0.09, 0.02), 0.82, 0.045,
                                         boxstyle="round,pad=0.01,rounding_size=0.01",
                                         linewidth=1, edgecolor='#334155', facecolor='#020617',
                                         transform=ax.transAxes)
    ax.add_patch(footer_rect)

    stats_text = "Konstruksi Arsitektur Model: 1 Input Layer  +  10 Hidden Layers  +  1 Output Layer (Softmax 6 Kelas)"
    ax.text(0.5, 0.042, stats_text, fontsize=10.5, fontweight='bold', color='#38bdf8', ha='center', va='center', transform=ax.transAxes)

    ax.axis('off')
    plt.tight_layout()
    output_path = 'model_layer_visualization.png'
    plt.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=300)
    plt.close()
    print(f"Visualisasi 10 hidden layer berhasil disimpan di: {output_path}")

if __name__ == '__main__':
    create_layer_visualization()
