import streamlit as st
import chromadb
import requests
from pathlib import Path

# 페이지 설정
st.set_page_config(
    page_title="RAG 테스트 시스템",
    page_icon="🔍",
    layout="wide"
)

# Ollama 설정
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "llama3.2:latest"

# ChromaDB 설정
DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"


def check_ollama_status():
    """Ollama 서버 상태 확인"""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            return True, model_names
        return False, []
    except:
        return False, []


def get_ollama_embedding(text: str) -> list:
    """Ollama를 사용하여 텍스트 임베딩 생성"""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": MODEL_NAME, "prompt": text},
            timeout=30
        )
        if response.status_code == 200:
            return response.json().get("embedding", [])
        return None
    except Exception as e:
        st.error(f"임베딩 오류: {e}")
        return None


def query_ollama(prompt: str, context: str = "") -> str:
    """Ollama LLM에 쿼리"""
    try:
        system_prompt = """당신은 주어진 문서 내용을 기반으로 질문에 답변하는 AI 어시스턴트입니다.

[답변 규칙]
1. 제공된 컨텍스트 정보를 기반으로 답변하세요.
2. 컨텍스트의 정보를 바탕으로 간단한 계산이나 추론이 필요한 경우, 계산 과정을 보여주며 답변하세요.
   예: "월 50만원 × 12개월 = 연 600만원"
3. 컨텍스트에 명시되지 않은 할인, 프로모션 등은 추측하지 마세요.
4. 컨텍스트에 관련 정보가 전혀 없으면 "제공된 문서에서 해당 정보를 찾을 수 없습니다."라고 답변하세요.
5. 답변은 한국어로 친절하게 작성하세요."""

        full_prompt = f"""컨텍스트:
{context}

질문: {prompt}

위 컨텍스트를 기반으로 질문에 답변하세요."""

        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": MODEL_NAME,
                "prompt": full_prompt,
                "system": system_prompt,
                "stream": False
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json().get("response", "응답을 생성할 수 없습니다.")
        return f"오류: {response.status_code}"
    except Exception as e:
        return f"LLM 쿼리 오류: {e}"


def get_embeddings_batch(texts: list) -> list:
    """여러 텍스트의 임베딩을 배치로 생성"""
    embeddings = []
    for text in texts:
        emb = get_ollama_embedding(text)
        if emb:
            embeddings.append(emb)
        else:
            embeddings.append([0.0] * 3072)
    return embeddings


@st.cache_resource
def init_chromadb():
    """ChromaDB 클라이언트 초기화"""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client


def load_documents():
    """data 폴더의 txt 파일 로드"""
    documents = []
    if DATA_DIR.exists():
        for txt_file in DATA_DIR.glob("*.txt"):
            with open(txt_file, "r", encoding="utf-8") as f:
                content = f.read()
                documents.append({
                    "filename": txt_file.name,
                    "content": content
                })
    return documents


def create_collection(client, documents):
    """문서를 ChromaDB 컬렉션에 저장"""
    # 기존 컬렉션 삭제 후 재생성
    try:
        client.delete_collection("rag_documents")
    except:
        pass

    collection = client.create_collection(name="rag_documents")

    # 모든 청크 수집
    all_chunks = []
    all_ids = []
    all_metadatas = []

    for i, doc in enumerate(documents):
        chunks = doc["content"].split("\n\n")
        for j, chunk in enumerate(chunks):
            if chunk.strip():
                all_chunks.append(chunk.strip())
                all_ids.append(f"{doc['filename']}_{j}")
                all_metadatas.append({"source": doc["filename"]})

    # 임베딩 생성 및 저장
    if all_chunks:
        embeddings = get_embeddings_batch(all_chunks)
        collection.add(
            documents=all_chunks,
            embeddings=embeddings,
            ids=all_ids,
            metadatas=all_metadatas
        )

    return collection


def search_documents(collection, query: str, n_results: int = 3):
    """문서 검색"""
    query_embedding = get_ollama_embedding(query)
    if not query_embedding:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    return results


# 메인 UI
st.title("🔍 RAG 테스트 시스템")
st.markdown("**Streamlit + Ollama (llama3.2) + ChromaDB 기반**")

# 사이드바
with st.sidebar:
    st.header("⚙️ 시스템 상태")

    # Ollama 상태 확인
    ollama_ok, models = check_ollama_status()
    if ollama_ok:
        st.success("✅ Ollama 서버 연결됨")
        if MODEL_NAME in models or any(MODEL_NAME.split(":")[0] in m for m in models):
            st.success(f"✅ {MODEL_NAME} 모델 사용 가능")
        else:
            st.warning(f"⚠️ {MODEL_NAME} 모델을 찾을 수 없습니다")
            st.info(f"사용 가능한 모델: {', '.join(models)}")
    else:
        st.error("❌ Ollama 서버에 연결할 수 없습니다")
        st.info("ollama serve 명령으로 서버를 시작하세요")

    st.divider()

    # 문서 관리
    st.header("📁 문서 관리")
    documents = load_documents()
    st.write(f"로드된 문서: {len(documents)}개")

    for doc in documents:
        with st.expander(doc["filename"]):
            st.text(doc["content"][:500] + "..." if len(doc["content"]) > 500 else doc["content"])

    if st.button("🔄 문서 인덱싱 (재)실행", type="primary"):
        if ollama_ok:
            with st.spinner("문서 인덱싱 중..."):
                client = init_chromadb()
                collection = create_collection(client, documents)
                st.session_state["collection_ready"] = True
                st.success(f"✅ {len(documents)}개 문서 인덱싱 완료!")
        else:
            st.error("Ollama 서버가 실행 중이어야 합니다")

# 메인 영역
tab1, tab2 = st.tabs(["💬 RAG 질의응답", "📋 테스트 예시 문장"])

with tab1:
    st.subheader("질문을 입력하세요")

    # 검색 결과 수 설정
    n_results = st.slider("검색할 문서 수", min_value=1, max_value=5, value=3)

    # 질문 입력
    user_query = st.text_input("질문", placeholder="예: 회사 본사는 어디에 있나요?")

    col1, col2 = st.columns([1, 4])
    with col1:
        search_btn = st.button("🔍 검색 및 답변", type="primary")

    if search_btn and user_query:
        if not ollama_ok:
            st.error("Ollama 서버가 실행 중이어야 합니다")
        elif "collection_ready" not in st.session_state:
            st.warning("먼저 사이드바에서 '문서 인덱싱 실행' 버튼을 클릭하세요")
        else:
            client = init_chromadb()
            try:
                collection = client.get_collection(name="rag_documents")

                # 문서 검색
                with st.spinner("관련 문서 검색 중..."):
                    results = search_documents(collection, user_query, n_results)

                # 검색 결과 표시
                st.subheader("📄 검색된 문서")
                retrieved_docs = results.get("documents", [[]])[0]
                metadatas = results.get("metadatas", [[]])[0]
                distances = results.get("distances", [[]])[0]

                context_text = ""
                for i, (doc, meta, dist) in enumerate(zip(retrieved_docs, metadatas, distances)):
                    with st.expander(f"문서 {i+1} - {meta.get('source', 'Unknown')} (유사도: {1-dist:.4f})"):
                        st.write(doc)
                    context_text += f"\n[출처: {meta.get('source', 'Unknown')}]\n{doc}\n"

                # LLM 응답 생성
                st.subheader("🤖 AI 답변")
                with st.spinner("답변 생성 중..."):
                    answer = query_ollama(user_query, context_text)
                    st.markdown(answer)

            except Exception as e:
                st.error(f"오류 발생: {e}")
                st.info("문서 인덱싱을 다시 실행해 보세요")

with tab2:
    st.subheader("📋 RAG 테스트용 예시 질문")
    st.markdown("아래 질문들을 복사하여 테스트해 보세요:")

    test_questions = [
        "회사 본사는 어디에 위치해 있나요?",
        "연차 휴가는 며칠인가요?",
        "ChatBot Pro의 설치 요구사항은 무엇인가요?",
        "무료 체험 기간은 얼마나 되나요?",
        "RAG란 무엇인가요?",
        "급여일은 언제인가요?",
        "API 호출 제한은 어떻게 되나요?",
        "재택 근무는 가능한가요?",
        "데이터 보안은 어떻게 관리되나요?",
        "벡터 데이터베이스에는 어떤 종류가 있나요?"
    ]

    for i, q in enumerate(test_questions, 1):
        col1, col2 = st.columns([4, 1])
        with col1:
            st.code(q, language=None)
        with col2:
            if st.button("📋 복사", key=f"copy_{i}"):
                st.toast(f"질문 {i}번이 선택되었습니다")

# 푸터
st.divider()
st.caption("RAG Test System v1.0 | Powered by Streamlit, Ollama, ChromaDB")
