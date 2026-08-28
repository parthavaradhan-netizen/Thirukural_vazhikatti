import os
import lancedb
import pandas as pd
import ollama
from pydantic import BaseModel, Field
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
from lancedb.rerankers import RRFReranker

DB_PATH = "./lancedb_kural"
CSV_PATH = "thirukkural_enriched.csv"
MODEL_NAME = "qwen2.5:3b"

# 1. Embedder Setup
embedder = (
    get_registry()
    .get("sentence-transformers")
    .create(name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
)

class KuralRecord(LanceModel):
    kural_no: int
    paal: str
    couplet: str
    meaning_ta: str
    meaning_en: str
    keywords: str
    situations: str
    search_text: str = embedder.SourceField()
    vector: Vector(embedder.ndims()) = embedder.VectorField()

# 2. Database Connection
db = lancedb.connect(DB_PATH)

def get_table():
    if "thirukkural" in db.list_tables():
        return db.open_table("thirukkural")
    
    df = pd.read_csv(CSV_PATH)
    col_kno = next((c for c in ['kural_no', 'Number', 'id', 'no'] if c in df.columns), df.columns[0])
    col_paal = next((c for c in ['paal', 'section', 'Paal'] if c in df.columns), '')
    col_couplet = next((c for c in ['couplet', 'Verse', 'Tamil', 'Line1'] if c in df.columns), '')
    col_m_en = next((c for c in ['meaning_en', 'Translation', 'English'] if c in df.columns), '')
    col_m_ta = next((c for c in ['meaning_ta', 'mv', 'sp', 'Tamil_Explanation'] if c in df.columns), '')

    df_clean = pd.DataFrame({
        "kural_no": df[col_kno].astype(int),
        "paal": df[col_paal].fillna("பொது அறம்") if col_paal else "அறத்துப்பால்",
        "couplet": df[col_couplet].fillna(""),
        "meaning_ta": df[col_m_ta].fillna(""),
        "meaning_en": df[col_m_en].fillna(""),
        "keywords": df["keywords"].fillna(""),
        "situations": df["situations"].fillna("")
    })

    df_clean["search_text"] = df_clean.apply(
        lambda r: f"Kural #{r['kural_no']} | Paal: {r['paal']}\nCouplet: {r['couplet']}\nTamil: {r['meaning_ta']}\nEnglish: {r['meaning_en']}\nKeywords: {r['keywords']}\nSituations: {r['situations']}",
        axis=1
    )

    tbl = db.create_table("thirukkural", schema=KuralRecord, mode="overwrite")
    tbl.add(df_clean.to_dict("records"))
    tbl.create_fts_index("search_text", replace=True)
    return tbl

table = get_table()

# 3. Intent Extraction
class KuralIntent(BaseModel):
    core_problem: str = Field(description="Summary in 1 sentence.")
    sparse_keywords_en: list[str] = Field(description="3-5 English keywords.")
    sparse_keywords_ta: list[str] = Field(description="3-5 Tamil keywords.")
    dense_search_text: str = Field(description="Philosophical description of dilemma.")

INTENT_SYSTEM_PROMPT = """You are an expert on Tirukkural. 
Analyze the user query. Output a short JSON object. 
Keep all string fields concise (under 20 words each) to avoid repetition."""

def extract_intent(user_input: str) -> KuralIntent:
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"User Situation: {user_input}"}
        ],
        format=KuralIntent.model_json_schema(),
        options={
            "temperature": 0.1,
            "repeat_penalty": 1.2,
            "num_predict": 300,
            "num_ctx": 2048
        }
    )
    try:
        return KuralIntent.model_validate_json(response.message.content.strip())
    except Exception:
        return KuralIntent(
            core_problem=user_input,
            sparse_keywords_en=[w.strip() for w in user_input.split() if len(w) > 2][:4],
            sparse_keywords_ta=["கல்வி", "அறிவு", "பொறை", "அறம்"],
            dense_search_text=f"Ethical teachings and wisdom regarding {user_input}."
        )

# 4. Hybrid Retrieval
def retrieve_kurals(intent: KuralIntent, top_k: int = 2) -> list[dict]:
    query_vector = embedder.compute_query_embeddings(intent.dense_search_text)[0]
    sparse_query = " ".join(intent.sparse_keywords_en + intent.sparse_keywords_ta)
    reranker = RRFReranker()
    
    results = (
        table.search(query_type="hybrid")
        .vector(query_vector)
        .text(sparse_query)
        .rerank(reranker)
        .limit(top_k)
        .to_pandas()
    )
    # Convert numpy types to native Python types for JSON serialization
    return results[['kural_no', 'paal', 'couplet', 'meaning_ta', 'meaning_en']].to_dict('records')

# 5. Counselor Guidance Generation
COUNSELOR_SYSTEM_PROMPT = """You are 'Valluvar AI' - an empathetic, wise life mentor grounded in the philosophy of the Tirukkural.
Structure your response cleanly:
1. Empathetic validation of the situation.
2. Direct connection to the provided Kural couplet.
3. Practical, actionable life advice."""

def generate_guidance(user_input: str, kurals: list[dict]) -> str:
    context_str = ""
    for k in kurals:
        context_str += f"\n---\nKural #{k['kural_no']} ({k['paal']})\nகுறள்: {k['couplet']}\nபொருள்: {k['meaning_ta']}\nEnglish: {k['meaning_en']}\n---"
    
    prompt = f"User Situation: \"{user_input}\"\n\nRetrieved Kural Wisdom:\n{context_str}\n\nProvide thoughtful guidance based on these verses."
    
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": COUNSELOR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0.3, "num_ctx": 2048}
    )
    return response.message.content
