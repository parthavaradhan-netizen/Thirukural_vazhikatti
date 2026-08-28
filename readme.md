# 📜 திருக்குறள் வழிகாட்டி (Tirukkural AI Life Mentor)

An offline, locally hosted **Retrieval-Augmented Generation (RAG)** system that translates modern real-world dilemmas, emotional conflicts, and workplace challenges into timeless ethical wisdom from the **1,330 couplets of Tirukkural**.

Built for privacy and low-resource hardware, running completely locally on consumer GPUs (e.g., NVIDIA GTX 1650 4GB).

---

## 🏗️ System Architecture

```text
[User Modern Situation / Query]
               │
               ▼
┌─────────────────────────────────────────┐
│  Step 1: Intent & Keyword Extraction   │  <-- Qwen 2.5 (3B via Ollama)
│  (Deconstructs query into virtues,      │
│   Paal, English/Tamil sparse keywords)  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Step 2: Hybrid Retrieval & RRF         │  <-- LanceDB + Tantivy FTS
│  • Dense: paraphrase-multilingual-MiniLM│
│  • Sparse: BM25 / Tantivy on Tamil+En   │
│  • Fusion: Reciprocal Rank Fusion (RRF) │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Step 3: Counselor Generation           │  <-- Qwen 2.5 (3B via Ollama)
│  (Generates empathetic guidance citing  │
│   the exact couplets and explanations)  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
       [CLI / Streamlit / Vue Web UI]

```

---

## 📁 Repository Structure

```text
Thurukural_AI_project/
├── backend/
│   ├── app.py                     # Flask REST API server
│   ├── rag_service.py             # Core LanceDB + Ollama RAG pipeline
│   ├── thirukkural_enriched.csv   # Pre-enriched 1,330 Kurals dataset
│   └── lancedb_kural/             # Local LanceDB vector & FTS tables
├── frontend/
│   └── index.html                 # Single-page Vue 3 + Tailwind CSS UI
├── scripts/
│   ├── enrich_local_csv.py        # One-time dataset enrichment script
│   └── app_cli.py                 # Interactive terminal (CLI) client
├── web_app.py                     # Standalone Streamlit interface
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation

```

---

## ⚙️ Prerequisites & Hardware Requirements

* **Operating System:** Windows 10/11, macOS, or Linux
* **Python:** Version `3.10` or `3.11`
* **GPU:** NVIDIA GPU with $\ge$ 4 GB VRAM (e.g., GTX 1650, RTX 3050) or CPU
* **Ollama:** Installed locally ([Download Ollama](https://ollama.com))

---

## 🚀 Getting Started

### 1. Clone & Setup Python Environment

```bash
# Clone the repository
git clone [https://github.com/your-username/thirukkural-ai-mentor.git](https://github.com/your-username/thirukkural-ai-mentor.git)
cd thirukkural-ai-mentor

# Create a virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

```

#### `requirements.txt`

```text
lancedb>=0.6.0
tantivy>=0.22.0
sentence-transformers>=2.7.0
pandas>=2.0.0
openpyxl>=3.1.0
ollama>=0.3.0
pydantic>=2.7.0
flask>=3.0.0
flask-cors>=4.0.0
streamlit>=1.35.0
tqdm>=4.66.0
requests>=2.31.0

```

---

### 2. Pull the Local LLM Model

Start the Ollama daemon and pull `qwen2.5:3b`:

```bash
# Start Ollama service (if not already running)
ollama serve

# Pull the model
ollama pull qwen2.5:3b

```

---

### 3. Prepare the Dataset (One-Time Setup)

If you haven't yet generated `thirukkural_enriched.csv`, run the batch processor to tag all 1,330 Kurals with modern situational keywords:

```bash
python scripts/enrich_local_csv.py

```

> *Note: This takes ~10–12 minutes on an RTX/GTX 1650 and supports auto-checkpointing/resume.*

---

## 💻 Running the Application

You can use the project via three different interfaces:

### Option A: Web UI (Flask REST API + Vue.js Frontend) — *Recommended*

1. **Start the Flask backend:**
```bash
python backend/app.py

```


*Backend runs at `http://localhost:5000`.*
2. **Open the frontend:**
* Open `frontend/index.html` directly in your browser, or serve it via Python:


```bash
python -m http.server 3000 --directory frontend

```


*Visit `http://localhost:3000`.*

---

### Option B: Streamlit Web App

Launch a lightweight all-in-one web interface:

```bash
streamlit run web_app.py

```

*Opens automatically at `http://localhost:8501`.*

---

### Option C: Terminal CLI

For direct command-line interaction:

```bash
python scripts/app_cli.py

```

---

## 📡 API Reference

### `POST /api/counsel`

Retrieves the top matching Kurals and produces life guidance based on a user situation.

#### Request Body

```json
{
  "situation": "I feel demotivated and keep putting off my exam preparation.",
  "top_k": 2
}

```

#### Response (`200 OK`)

```json
{
  "status": "success",
  "extracted_intent": {
    "core_problem": "Procrastination and lack of study discipline.",
    "sparse_keywords_en": ["procrastination", "laziness", "discipline", "delay"],
    "sparse_keywords_ta": ["மடியின்மை", "சோம்பல்", "முயற்சி"],
    "dense_search_text": "Ethical teachings on overcoming idleness and taking purposeful action."
  },
  "kurals": [
    {
      "kural_no": 107,
      "paal": "அறத்துப்பால் (Virtue)",
      "couplet": "மடிமடிக் கொண்டொழுகும் பேதை பிறந்த குடிமடிந்து குற்ற மலிந்து.",
      "meaning_ta": "சோம்பலைத் தன் வாழ்க்கையாகக் கொண்ட பேதை பிறந்த குடியானது கெட்டு அழியும்.",
      "meaning_en": "The fool who indulges in idleness destroys their lineage and honor."
    }
  ],
  "guidance": "It is completely natural to experience periods of fatigue, but Valluvar reminds us that habitual delay eats away at our potential..."
}

```

---

## 🔧 Performance & Optimization Notes

* **VRAM Guard:** `rag_service.py` sets `num_predict: 300` and `repeat_penalty: 1.2` during intent extraction to prevent token generation loops on Indic scripts while keeping VRAM strictly under **3.2 GB**.
* **Disk-Backed Retrieval:** LanceDB uses native Apache Arrow storage, ensuring vector lookups and BM25 Tantivy queries execute in under 15ms.

---

## 📜 License

This project is licensed under the MIT License. The Tirukkural verses and commentaries are part of the public domain.

```

