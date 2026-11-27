# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing import image
# pyrefly: ignore [missing-import]
import numpy as np
import os
import base64
import io
# pyrefly: ignore [missing-import]
from werkzeug.utils import secure_filename
# pyrefly: ignore [missing-import]
from flasgger import Swagger
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
swagger = Swagger(app, template={
    "info": {
        "title": "API Prediksi Kesegaran Ikan (CNN MobileNetV2)",
        "description": "API untuk memprediksi jenis dan tingkat kesegaran ikan menggunakan model Deep Learning berarsitektur MobileNetV2.",
        "version": "1.0.0"
    }
})

# Konfigurasi folder upload dan tipe file
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # Max 16MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

# Pastikan folder uploads ada
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Path model
MODEL_PATH = 'model_prediksi_ikan.h5'
CLASS_NAMES = ['Gerabah tidak segar', 'Kembung tidak segar', 'Kuniran tidak segar', 'gerabah segar', 'kembung segar', 'kuniran segar']

# Muat model secara global agar tidak me-load ulang setiap kali prediksi
print("Memuat model CNN...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model berhasil dimuat!")
except Exception as e:
    print(f"Error memuat model: {e}")
    model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    """
    Status Kesehatan API
    Memeriksa apakah server dan model CNN berjalan dengan baik.
    ---
    tags:
      - System
    responses:
      200:
        description: API dan Model berjalan normal
        schema:
          type: object
          properties:
            status:
              type: string
              example: healthy
            model_loaded:
              type: boolean
              example: true
            architecture:
              type: string
              example: MobileNetV2
            input_shape:
              type: array
              items:
                type: integer
              example: [224, 224, 3]
            allowed_extensions:
              type: array
              items:
                type: string
              example: ["png", "jpg", "jpeg", "webp"]
      500:
        description: Model gagal dimuat
    """
    is_loaded = model is not None
    status_code = 200 if is_loaded else 500
    return jsonify({
        'status': 'healthy' if is_loaded else 'degraded',
        'model_loaded': is_loaded,
        'architecture': 'MobileNetV2',
        'input_shape': [224, 224, 3],
        'allowed_extensions': list(ALLOWED_EXTENSIONS)
    }), status_code

@app.route('/classes', methods=['GET'])
def get_classes():
    """
    Daftar Kelas & Kategori Kesegaran Ikan
    Mendapatkan seluruh jenis ikan dan status kesegaran yang didukung oleh model.
    ---
    tags:
      - Informasi
    responses:
      200:
        description: Berhasil mendapatkan daftar kelas
        schema:
          type: object
          properties:
            total_classes:
              type: integer
              example: 6
            classes:
              type: array
              items:
                type: string
              example: ["Gerabah tidak segar", "Kembung tidak segar", "Kuniran tidak segar", "Gerabah segar", "Kembung segar", "Kuniran segar"]
            species:
              type: array
              items:
                type: string
              example: ["Gerabah", "Kembung", "Kuniran"]
            status_categories:
              type: array
              items:
                type: string
              example: ["Segar", "Tidak Segar"]
    """
    formatted_classes = [c.capitalize() for c in CLASS_NAMES]
    return jsonify({
        'total_classes': len(CLASS_NAMES),
        'classes': formatted_classes,
        'species': ['Gerabah', 'Kembung', 'Kuniran'],
        'status_categories': ['Segar', 'Tidak Segar']
    })

@app.route('/model/info', methods=['GET'])
def model_info():
    """
    Informasi Detail Model CNN
    Mendapatkan metadata arsitektur model, file format yang tersedia, dan konfigurasi input.
    ---
    tags:
      - Informasi
    responses:
      200:
        description: Berhasil mendapatkan informasi model
        schema:
          type: object
          properties:
            model_name:
              type: string
              example: CNN MobileNetV2 Fish Freshness Classifier
            model_file:
              type: string
              example: model_prediksi_ikan.h5
            tflite_available:
              type: boolean
              example: true
            tfjs_available:
              type: boolean
              example: true
            input_size:
              type: string
              example: 224x224
            normalization:
              type: string
              example: tf.keras.applications.mobilenet_v2.preprocess_input [-1, 1]
    """
    tflite_exists = os.path.exists('model_prediksi_ikan.tflite')
    tfjs_exists = os.path.exists('model_tfjs')
    
    return jsonify({
        'model_name': 'CNN MobileNetV2 Fish Freshness & Species Classifier',
        'model_file': MODEL_PATH,
        'tflite_available': tflite_exists,
        'tfjs_available': tfjs_exists,
        'input_size': '224x224',
        'normalization': 'MobileNetV2 preprocess_input [-1, 1]',
        'total_classes': len(CLASS_NAMES)
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediksi Jenis dan Kesegaran Ikan
    Upload gambar ikan (.jpg, .jpeg, .png, .webp) untuk mendapatkan hasil prediksi dari model CNN.
    ---
    tags:
      - Prediksi
    consumes:
      - multipart/form-data
    parameters:
      - name: file
        in: formData
        type: file
        required: true
        description: Gambar ikan yang akan diprediksi
    responses:
      200:
        description: Berhasil melakukan prediksi
        schema:
          type: object
          properties:
            success:
              type: boolean
              example: true
            prediction:
              type: string
              example: Kembung Segar
            confidence:
              type: number
              example: 94.5
            details:
              type: array
              items:
                type: object
                properties:
                  class:
                    type: string
                  probability:
                    type: number
      400:
        description: Bad Request (File tidak ada atau format salah)
      500:
        description: Internal Server Error (Model belum dilatih atau error sistem)
    """
    if model is None:
        return jsonify({'error': 'Model tidak ditemukan. Pastikan Anda sudah melatih model terlebih dahulu.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'File belum dipilih'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Preprocessing gambar
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            
            # Normalisasi khusus MobileNetV2
            # pyrefly: ignore [missing-import]
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            img_array = preprocess_input(img_array)
            
            # Prediksi
            predictions = model.predict(img_array)
            predicted_class_index = np.argmax(predictions[0])
            predicted_class_name = CLASS_NAMES[predicted_class_index].capitalize()
            confidence = float(predictions[0][predicted_class_index] * 100)
            
            # Detail semua probabilitas
            details = []
            for i, class_name in enumerate(CLASS_NAMES):
                details.append({
                    'class': class_name.capitalize(),
                    'probability': float(predictions[0][i] * 100)
                })
            
            # Hapus file setelah diprediksi agar storage tidak penuh
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'prediction': predicted_class_name,
                'confidence': round(confidence, 2),
                'details': details
            })
            
        except Exception as e:
            return jsonify({'error': f'Terjadi kesalahan saat memproses gambar: {str(e)}'}), 500
            
    return jsonify({'error': 'Tipe file tidak didukung. Gunakan JPG, JPEG, atau PNG'}), 400

@app.route('/predict/base64', methods=['POST'])
def predict_base64():
    """
    Prediksi Menggunakan Gambar Base64
    Kirim string gambar berformat Base64 (misal dari aplikasi Mobile/Flutter/Android).
    ---
    tags:
      - Prediksi
    consumes:
      - application/json
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          required:
            - image
          properties:
            image:
              type: string
              description: String gambar berformat Base64 (dengan atau tanpa prefix data:image/...)
              example: "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
    responses:
      200:
        description: Berhasil melakukan prediksi
      400:
        description: Bad Request (Format Base64 tidak valid)
      500:
        description: Internal Server Error
    """
    if model is None:
        return jsonify({'error': 'Model tidak ditemukan. Pastikan Anda sudah melatih model terlebih dahulu.'}), 500

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'Payload JSON harus berisi field "image" berformat Base64'}), 400

    base64_str = data['image']
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]

    try:
        image_bytes = base64.b64decode(base64_str)
        img = image.load_img(io.BytesIO(image_bytes), target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

# pyrefly: ignore [missing-import]
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        img_array = preprocess_input(img_array)

        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions[0])
        predicted_class_name = CLASS_NAMES[predicted_class_index].capitalize()
        confidence = float(predictions[0][predicted_class_index] * 100)

        details = []
        for i, class_name in enumerate(CLASS_NAMES):
            details.append({
                'class': class_name.capitalize(),
                'probability': float(predictions[0][i] * 100)
            })

        return jsonify({
            'success': True,
            'prediction': predicted_class_name,
            'confidence': round(confidence, 2),
            'details': details
        })
    except Exception as e:
        return jsonify({'error': f'Terjadi kesalahan saat memproses gambar Base64: {str(e)}'}), 400

if __name__ == '__main__':
    # host='0.0.0.0' mengizinkan akses dari jaringan eksternal (seperti device Android Anda)
    app.run(host='0.0.0.0', debug=True, port=5001)
