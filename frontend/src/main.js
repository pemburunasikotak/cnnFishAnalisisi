import './style.css';

const API_BASE_URL = 'http://localhost:5001';

const app = document.querySelector('#app');

// Render initial HTML Layout
app.innerHTML = `
  <div class="container">
    <!-- Navbar -->
    <header class="navbar">
      <div class="brand">
        <div class="brand-icon">🐟</div>
        <div class="brand-text">
          <h1>Fish AI Inspector</h1>
          <p>Klasifikasi Jenis & Kesegaran Ikan MobileNetV2 CNN</p>
        </div>
      </div>
      <div id="api-status" class="api-status-badge">
        <span class="status-dot"></span>
        <span id="status-text">Memeriksa API...</span>
      </div>
    </header>

    <!-- Main Content Grid -->
    <main class="main-grid">
      <!-- Input & Upload Section -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">📷 Upload Foto Ikan</h2>
          <p class="card-subtitle">Pilih gambar ikan (Gerabah, Kembung, Kuniran) format JPG, PNG, WEBP</p>
        </div>

        <div id="dropzone" class="dropzone">
          <span class="dropzone-icon">📤</span>
          <p class="dropzone-text">Tarik & Lepas Foto Ikan ke Sini</p>
          <p class="dropzone-subtext">atau klik untuk membuka file komputer</p>
          <input type="file" id="file-input" accept="image/png, image/jpeg, image/jpg, image/webp" />
        </div>

        <!-- Image Preview -->
        <div id="preview-container" class="preview-container">
          <img id="preview-img" class="preview-img" src="" alt="Preview Gambar" />
          <div class="preview-actions">
            <button id="btn-remove-img" class="btn-icon" title="Hapus Gambar">✕</button>
          </div>
        </div>

        <!-- Predict Button -->
        <button id="btn-predict" class="btn-predict" disabled>
          <span id="btn-text">Analisis Kesegaran Ikan</span>
          <span id="btn-spinner" class="spinner"></span>
        </button>

        <!-- Sample Images -->
        <div class="samples-section">
          <h4 class="samples-title">Atau Coba Sampel Gambar Berikut:</h4>
          <div class="samples-grid">
            <img src="/samples/kembung_segar.jpg" class="sample-thumb" data-label="Kembung Segar" title="Sampel Kembung Segar" />
            <img src="/samples/kembung_tidak_segar.jpg" class="sample-thumb" data-label="Kembung Tidak Segar" title="Sampel Kembung Tidak Segar" />
            <img src="/samples/gerabah_segar.jpg" class="sample-thumb" data-label="Gerabah Segar" title="Sampel Gerabah Segar" />
            <img src="/samples/gerabah_tidak_segar.jpg" class="sample-thumb" data-label="Gerabah Tidak Segar" title="Sampel Gerabah Tidak Segar" />
            <img src="/samples/kuniran_segar.jpg" class="sample-thumb" data-label="Kuniran Segar" title="Sampel Kuniran Segar" />
            <img src="/samples/kuniran_tidak_segar.jpg" class="sample-thumb" data-label="Kuniran Tidak Segar" title="Sampel Kuniran Tidak Segar" />
          </div>
        </div>
      </section>

      <!-- Results & Metrics Section -->
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">📊 Hasil Prediksi AI</h2>
          <p class="card-subtitle">Deteksi jenis spesies dan tingkat kesegaran ikan</p>
        </div>

        <!-- Placeholder State -->
        <div id="results-placeholder" class="results-placeholder">
          <div class="results-placeholder-icon">🔬</div>
          <h3>Belum Ada Gambar Menganalisis</h3>
          <p style="font-size:0.85rem; margin-top:0.4rem;">Upload gambar foto ikan di sebelah kiri atau pilih sampel untuk melihat hasil deteksi CNN.</p>
        </div>

        <!-- Result View (Hidden initially) -->
        <div id="results-main" class="result-card-main">
          <div id="prediction-hero" class="prediction-hero">
            <div>
              <span class="hero-label">Hasil Prediksi Utamanya</span>
              <h3 id="hero-title" class="hero-prediction">Kembung Segar</h3>
            </div>
            <div class="confidence-pill">
              <div id="hero-confidence" class="confidence-val">98.5%</div>
              <div class="confidence-lbl">Tingkat Keyakinan</div>
            </div>
          </div>

          <h4 style="font-size:0.9rem; font-weight:700; margin-bottom:1rem; color:#e5e7eb;">Detail Probabilitas per Kategori:</h4>
          <div id="prob-list" class="prob-list">
            <!-- Dynamic probability bars inserted here -->
          </div>
        </div>

        <!-- Model Info Footer -->
        <div class="model-stats-footer">
          <div class="stat-box">
            <h4>Arsitektur</h4>
            <p id="stat-arch">MobileNetV2</p>
          </div>
          <div class="stat-box">
            <h4>Input Matrix</h4>
            <p id="stat-size">224x224</p>
          </div>
          <div class="stat-box">
            <h4>Total Kelas</h4>
            <p id="stat-classes">6 Kelas</p>
          </div>
        </div>
      </section>
    </main>
  </div>
`;

// Element Selectors
const dropzone = document.querySelector('#dropzone');
const fileInput = document.querySelector('#file-input');
const previewContainer = document.querySelector('#preview-container');
const previewImg = document.querySelector('#preview-img');
const btnRemoveImg = document.querySelector('#btn-remove-img');
const btnPredict = document.querySelector('#btn-predict');
const btnText = document.querySelector('#btn-text');
const btnSpinner = document.querySelector('#btn-spinner');

const resultsPlaceholder = document.querySelector('#results-placeholder');
const resultsMain = document.querySelector('#results-main');
const predictionHero = document.querySelector('#prediction-hero');
const heroTitle = document.querySelector('#hero-title');
const heroConfidence = document.querySelector('#hero-confidence');
const probList = document.querySelector('#prob-list');

const apiStatusBadge = document.querySelector('#api-status');
const statusText = document.querySelector('#status-text');

let selectedFile = null;

// 1. Check API Health on Startup
async function checkApiHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    const data = await res.json();
    if (data.status === 'healthy') {
      apiStatusBadge.classList.remove('offline');
      statusText.textContent = 'API Connected (0.0.0.0:5001)';
    } else {
      throw new Error('API Degraded');
    }
  } catch (err) {
    apiStatusBadge.classList.add('offline');
    statusText.textContent = 'API Offline (Port 5001)';
  }
}
checkApiHealth();

// 2. Dropzone & File Events
dropzone.addEventListener('click', () => fileInput.click());

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragover');
});

dropzone.addEventListener('dragleave', () => {
  dropzone.classList.remove('dragover');
});

dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFileSelect(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFileSelect(e.target.files[0]);
  }
});

function handleFileSelect(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    dropzone.style.display = 'none';
    previewContainer.style.display = 'block';
    btnPredict.disabled = false;
  };
  reader.readAsDataURL(file);
}

btnRemoveImg.addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src = '';
  previewContainer.style.display = 'none';
  dropzone.style.display = 'block';
  btnPredict.disabled = true;
});

// 3. Predict Handler
btnPredict.addEventListener('click', async () => {
  if (!selectedFile) return;

  btnPredict.disabled = true;
  btnText.textContent = 'Menganalisis Gambar...';
  btnSpinner.style.display = 'inline-block';

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      body: formData
    });

    const data = await res.json();
    if (res.ok && data.success) {
      renderResults(data);
    } else {
      alert(`Error API: ${data.error || 'Gagal memproses gambar'}`);
    }
  } catch (err) {
    alert('Gagal terhubung ke API Flask. Pastikan server app.py berjalan di port 5001.');
  } finally {
    btnPredict.disabled = false;
    btnText.textContent = 'Analisis Kesegaran Ikan';
    btnSpinner.style.display = 'none';
  }
});

// 4. Sample Images Click Handler
document.querySelectorAll('.sample-thumb').forEach((thumb) => {
  thumb.addEventListener('click', async () => {
    const imgSrc = thumb.src;
    btnPredict.disabled = true;
    btnText.textContent = 'Mengunduh Sampel...';
    btnSpinner.style.display = 'inline-block';

    try {
      const response = await fetch(imgSrc);
      const blob = await response.blob();
      const file = new File([blob], 'sample.jpg', { type: 'image/jpeg' });
      handleFileSelect(file);
      
      // Auto trigger prediction
      setTimeout(() => {
        btnPredict.click();
      }, 200);
    } catch (e) {
      alert('Gagal memuat sampel gambar.');
    }
  });
});

// 5. Render Result Card & Bars
function renderResults(data) {
  resultsPlaceholder.style.display = 'none';
  resultsMain.style.display = 'block';

  const isTidakSegar = data.prediction.toLowerCase().includes('tidak segar');
  
  heroTitle.textContent = data.prediction;
  heroConfidence.textContent = `${data.confidence}%`;

  if (isTidakSegar) {
    predictionHero.classList.add('busuk');
    heroConfidence.classList.add('busuk');
  } else {
    predictionHero.classList.remove('busuk');
    heroConfidence.classList.remove('busuk');
  }

  // Sort details highest probability first
  const sortedDetails = [...data.details].sort((a, b) => b.probability - a.probability);

  probList.innerHTML = sortedDetails.map((item) => {
    const isTop = item.class.toLowerCase() === data.prediction.toLowerCase();
    const isBusukItem = item.class.toLowerCase().includes('tidak segar');
    const fillClass = isTop ? (isBusukItem ? 'bar-fill top-match busuk' : 'bar-fill top-match') : 'bar-fill';
    
    return `
      <div class="prob-item">
        <div class="prob-header">
          <span class="prob-name">${item.class}</span>
          <span class="prob-pct">${item.probability.toFixed(2)}%</span>
        </div>
        <div class="bar-bg">
          <div class="${fillClass}" style="width: ${Math.max(item.probability, 2)}%"></div>
        </div>
      </div>
    `;
  }).join('');
}
