"""AI 공감 다이어리 - Streamlit 버전

원본 Next.js 앱(PRD.md, FR-1~FR-12)의 기능을 그대로 옮긴 단일 파일 Streamlit 앱.
- 오늘의 일기 작성 → OpenAI 감정 분석/공감 메시지 생성 → 저장
- 지난 일기 목록(감정 필터, 키워드 검색), 상세보기, 수정/재분석, 삭제
- 월별 감정 통계
- OPENAI_API_KEY / OPENAI_MODEL 은 프로젝트 루트 .env 에서 읽는다 (모델 하드코딩 금지).
- 데이터는 이 파일과 같은 폴더의 diary_data.db(SQLite)에 저장한다
  (Next.js 버전이 쓰는 prisma/dev.db와는 별도의 파일이다).

실행 방법:
    pip install -r requirements.txt
    streamlit run app.py
"""

import html as html_lib
import json
import os
import random
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# 환경 설정
# ---------------------------------------------------------------------------
load_dotenv()

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "diary_data.db"

DEFAULT_MODEL = "gpt-5.5"
ANALYSIS_TIMEOUT_SECONDS = 15
MAX_CONTENT_LENGTH = 5000

# ---------------------------------------------------------------------------
# 상수 (원본 src/types/diary.ts, emotion-visuals.ts, fallback-messages.ts,
# safety.ts, emotion-analysis.ts 의 값을 그대로 옮김)
# ---------------------------------------------------------------------------
PRIMARY_EMOTIONS = ["JOY", "SADNESS", "ANGER", "ANXIETY", "CALM", "OTHER"]

PRIMARY_EMOTION_LABELS = {
    "JOY": "기쁨",
    "SADNESS": "슬픔",
    "ANGER": "분노",
    "ANXIETY": "불안",
    "CALM": "평온",
    "OTHER": "기타",
}

EMOTION_VISUALS = {
    "JOY": {"bg": "#f3e4c8", "dot": "#a9720b", "emoji": "☀️"},
    "SADNESS": {"bg": "#dce6ef", "dot": "#5b7b9c", "emoji": "🌧️"},
    "ANGER": {"bg": "#ead9d0", "dot": "#a85c3f", "emoji": "🔥"},
    "ANXIETY": {"bg": "#e4def0", "dot": "#7b6fa8", "emoji": "🌿"},
    "CALM": {"bg": "#dcebe0", "dot": "#4f8f68", "emoji": "🍃"},
    "OTHER": {"bg": "#e9e2d8", "dot": "#8a7a6b", "emoji": "💭"},
}

FALLBACK_EMPATHY_MESSAGES = [
    "오늘 하루도 애쓰셨어요. 지금은 마음을 온전히 읽어드리진 못했지만, 당신의 하루는 그 자체로 의미가 있어요.",
    "생각을 정리하는 데 시간이 조금 걸렸나봐요. 그래도 오늘 하루를 기록해준 당신에게 고맙다는 말을 전하고 싶어요.",
    "지금은 마음을 온전히 읽어드리지 못했지만, 당신이 오늘을 버텨낸 것만으로도 충분히 잘하고 있어요.",
    "잠시 응답이 어려웠어요. 어떤 하루를 보냈든, 이렇게 글로 남겨준 것만으로도 당신은 스스로를 잘 돌보고 있는 거예요.",
]

SAFETY_RESOURCES_TEXT = (
    "많이 힘드셨겠어요. 혼자 견디기 어렵다면 아래 도움을 받을 수 있는 곳에 꼭 연락해보세요.\n"
    "· 자살예방상담전화 109 (24시간, 무료)\n"
    "· 정신건강 위기상담전화 1577-0199 (24시간)\n"
    "· 청소년전화 1388\n"
    "이 안내는 전문적인 상담·치료를 대신하지 않아요. 가까운 사람이나 전문가에게 도움을 요청하는 것도 좋은 방법이에요."
)

SYSTEM_PROMPT = """당신은 "AI 공감 다이어리"라는 개인용 감성 다이어리 앱의 감정 분석 도우미입니다.
사용자가 오늘 있었던 일을 적은 일기 원문을 읽고, 아래 JSON 스키마에 맞춰 응답하세요.
반드시 JSON 객체 하나만 출력하고, 그 외 설명 텍스트는 절대 포함하지 마세요.

JSON 스키마:
{
  "primaryEmotion": "JOY" | "SADNESS" | "ANGER" | "ANXIETY" | "CALM" | "OTHER" 중 하나 (가장 두드러진 감정),
  "secondaryEmotions": string[] (0~3개, 보조적으로 느껴지는 감정을 짧은 한국어 단어로, 선택 사항),
  "empathyMessage": string (한국어로 작성, 300자 이내. 사용자를 평가하거나 조언을 강요하지 말고 따뜻하게 공감하는 톤),
  "safetyFlag": boolean (자해, 자살, 극단적인 위기 표현이 감지되면 true, 아니면 false),
  "safetyMessage": string | null (safetyFlag가 true일 때만 짧은 안내 문장, 그 외에는 null)
}

주의사항:
- 사용자를 평가, 훈계, 진단하지 마세요.
- 의학적 진단이나 처방을 내리지 마세요.
- empathyMessage는 반드시 한국어로, 300자를 넘지 않게 작성하세요."""


# ---------------------------------------------------------------------------
# DB 계층 (원본 prisma/schema.prisma, src/lib/diary-repository.ts 대응)
# ---------------------------------------------------------------------------
def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session():
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with db_session() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS diary_entries (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS emotion_analyses (
                id TEXT PRIMARY KEY,
                diary_entry_id TEXT NOT NULL UNIQUE,
                primary_emotion TEXT NOT NULL,
                secondary_emotions TEXT NOT NULL DEFAULT '[]',
                empathy_message TEXT NOT NULL,
                safety_flag INTEGER NOT NULL DEFAULT 0,
                safety_message TEXT,
                status TEXT NOT NULL DEFAULT 'PENDING',
                model_used TEXT NOT NULL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (diary_entry_id) REFERENCES diary_entries(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_diary_created_at ON diary_entries(created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analysis_emotion ON emotion_analyses(primary_emotion)")


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_for_search(text: str) -> str:
    return " ".join(text.strip().lower().split())


def build_entry_dict(entry_row, analysis_row):
    entry = dict(entry_row)
    if analysis_row is None:
        entry["emotion_analysis"] = None
        return entry

    analysis = dict(analysis_row)
    try:
        secondary = json.loads(analysis["secondary_emotions"])
        if not isinstance(secondary, list):
            secondary = []
    except (json.JSONDecodeError, TypeError):
        secondary = []

    analysis["secondary_emotions"] = [s for s in secondary if isinstance(s, str)]
    analysis["safety_flag"] = bool(analysis["safety_flag"])
    # FR-8: 원문(수정)이 분석보다 더 최근이면 "오래된 분석"으로 간주한다.
    analysis["is_stale"] = entry["updated_at"] > analysis["updated_at"]
    entry["emotion_analysis"] = analysis
    return entry


def create_diary_entry(content: str) -> str:
    entry_id = str(uuid.uuid4())
    ts = now_iso()
    with db_session() as conn:
        conn.execute(
            "INSERT INTO diary_entries (id, content, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (entry_id, content, ts, ts),
        )
    return entry_id


def save_emotion_analysis(diary_entry_id: str, result: dict, increment_retry: bool = False) -> None:
    with db_session() as conn:
        existing = conn.execute(
            "SELECT retry_count FROM emotion_analyses WHERE diary_entry_id = ?",
            (diary_entry_id,),
        ).fetchone()

        if existing is not None:
            retry_count = existing["retry_count"] + 1 if increment_retry else existing["retry_count"]
        else:
            retry_count = 0

        ts = now_iso()
        secondary_json = json.dumps(result["secondaryEmotions"], ensure_ascii=False)

        if existing is not None:
            conn.execute(
                """
                UPDATE emotion_analyses
                SET primary_emotion = ?, secondary_emotions = ?, empathy_message = ?,
                    safety_flag = ?, safety_message = ?, status = ?, model_used = ?,
                    retry_count = ?, updated_at = ?
                WHERE diary_entry_id = ?
                """,
                (
                    result["primaryEmotion"],
                    secondary_json,
                    result["empathyMessage"],
                    int(result["safetyFlag"]),
                    result["safetyMessage"],
                    result["status"],
                    result["modelUsed"],
                    retry_count,
                    ts,
                    diary_entry_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO emotion_analyses
                    (id, diary_entry_id, primary_emotion, secondary_emotions, empathy_message,
                     safety_flag, safety_message, status, model_used, retry_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    diary_entry_id,
                    result["primaryEmotion"],
                    secondary_json,
                    result["empathyMessage"],
                    int(result["safetyFlag"]),
                    result["safetyMessage"],
                    result["status"],
                    result["modelUsed"],
                    retry_count,
                    ts,
                    ts,
                ),
            )


def get_diary_entry_by_id(entry_id: str):
    with db_session() as conn:
        entry = conn.execute("SELECT * FROM diary_entries WHERE id = ?", (entry_id,)).fetchone()
        if entry is None:
            return None
        analysis = conn.execute(
            "SELECT * FROM emotion_analyses WHERE diary_entry_id = ?", (entry_id,)
        ).fetchone()
    return build_entry_dict(entry, analysis)


def list_diary_entries(emotion: str | None = None, keyword: str | None = None):
    with db_session() as conn:
        if emotion and emotion in PRIMARY_EMOTIONS:
            rows = conn.execute(
                """
                SELECT e.* FROM diary_entries e
                JOIN emotion_analyses a ON a.diary_entry_id = e.id
                WHERE a.primary_emotion = ?
                ORDER BY e.created_at DESC
                """,
                (emotion,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM diary_entries ORDER BY created_at DESC").fetchall()

        entries = []
        for row in rows:
            analysis = conn.execute(
                "SELECT * FROM emotion_analyses WHERE diary_entry_id = ?", (row["id"],)
            ).fetchone()
            entries.append(build_entry_dict(row, analysis))

    normalized_keyword = normalize_for_search(keyword) if keyword else ""
    if not normalized_keyword:
        return entries
    return [e for e in entries if normalized_keyword in normalize_for_search(e["content"])]


def update_diary_content(entry_id: str, content: str) -> None:
    ts = now_iso()
    with db_session() as conn:
        conn.execute(
            "UPDATE diary_entries SET content = ?, updated_at = ? WHERE id = ?",
            (content, ts, entry_id),
        )


def delete_diary_entry(entry_id: str) -> None:
    with db_session() as conn:
        conn.execute("DELETE FROM emotion_analyses WHERE diary_entry_id = ?", (entry_id,))
        conn.execute("DELETE FROM diary_entries WHERE id = ?", (entry_id,))


def get_emotion_stats(start_iso: str, end_iso: str):
    counts = {code: 0 for code in PRIMARY_EMOTIONS}
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT a.primary_emotion FROM emotion_analyses a
            JOIN diary_entries e ON e.id = a.diary_entry_id
            WHERE e.created_at >= ? AND e.created_at < ?
            """,
            (start_iso, end_iso),
        ).fetchall()

    for row in rows:
        emotion = row["primary_emotion"] if row["primary_emotion"] in PRIMARY_EMOTIONS else "OTHER"
        counts[emotion] += 1
    return counts, len(rows)


# ---------------------------------------------------------------------------
# 검증 (원본 src/lib/validation.ts 대응, FR-1/FR-8)
# ---------------------------------------------------------------------------
def validate_diary_content(content: str) -> str | None:
    if content is None:
        return "내용을 입력해 주세요."
    if len(content) > MAX_CONTENT_LENGTH:
        return f"{MAX_CONTENT_LENGTH:,}자를 넘을 수 없어요."
    if len(content.strip()) < 1:
        return "내용을 입력해 주세요."
    return None


# ---------------------------------------------------------------------------
# OpenAI 연동 (원본 src/lib/openai.ts, emotion-analysis.ts 대응, FR-2/FR-4)
# ---------------------------------------------------------------------------
_client_cache: dict = {}


def get_openai_client() -> OpenAI | None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    if _client_cache.get("key") != api_key:
        _client_cache["client"] = OpenAI(api_key=api_key, timeout=ANALYSIS_TIMEOUT_SECONDS)
        _client_cache["key"] = api_key
    return _client_cache["client"]


def get_openai_model() -> str:
    # 모델명은 하드코딩하지 않고 .env의 OPENAI_MODEL로만 결정한다 (기본값 gpt-5.5).
    return os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL


def pick_fallback_message() -> str:
    return random.choice(FALLBACK_EMPATHY_MESSAGES)


def build_fallback_result(model_used: str) -> dict:
    return {
        "status": "FAILED_FALLBACK",
        "primaryEmotion": "OTHER",
        "secondaryEmotions": [],
        "empathyMessage": pick_fallback_message(),
        "safetyFlag": False,
        "safetyMessage": None,
        "modelUsed": model_used,
    }


def validate_analysis_payload(data) -> dict:
    if not isinstance(data, dict):
        raise ValueError("응답이 JSON 객체가 아닙니다.")

    primary = data.get("primaryEmotion")
    if primary not in PRIMARY_EMOTIONS:
        raise ValueError(f"primaryEmotion 값이 유효하지 않습니다: {primary!r}")

    secondary = data.get("secondaryEmotions") or []
    if not isinstance(secondary, list) or not all(isinstance(item, str) for item in secondary):
        raise ValueError("secondaryEmotions는 문자열 배열이어야 합니다.")

    message = data.get("empathyMessage")
    if not isinstance(message, str) or not (1 <= len(message) <= 300):
        raise ValueError("empathyMessage는 1~300자의 문자열이어야 합니다.")

    safety_flag = bool(data.get("safetyFlag", False))
    safety_message = data.get("safetyMessage")
    if safety_message is not None and not isinstance(safety_message, str):
        raise ValueError("safetyMessage는 문자열 또는 null이어야 합니다.")

    return {
        "primaryEmotion": primary,
        "secondaryEmotions": secondary[:3],
        "empathyMessage": message,
        "safetyFlag": safety_flag,
        "safetyMessage": safety_message if safety_flag else None,
    }


def analyze_emotion(content: str) -> dict:
    """실패(네트워크 오류, 4xx/5xx, 타임아웃, 스키마 검증 실패) 시 예외를 던지지 않고
    FR-4 정책에 따라 폴백 결과를 반환한다. 원본 에러는 서버(터미널) 로그에만 남긴다."""
    model = get_openai_model()
    client = get_openai_client()
    if client is None:
        print("[emotion-analysis] OPENAI_API_KEY가 없어 폴백으로 전환합니다.")
        return build_fallback_result(model)

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            response_format={"type": "json_object"},
            timeout=ANALYSIS_TIMEOUT_SECONDS,
        )
        raw_content = completion.choices[0].message.content
        if not raw_content:
            raise ValueError("OpenAI 응답에 content가 없습니다.")

        parsed = json.loads(raw_content)
        validated = validate_analysis_payload(parsed)

        return {
            "status": "SUCCESS",
            "primaryEmotion": validated["primaryEmotion"],
            "secondaryEmotions": validated["secondaryEmotions"],
            "empathyMessage": validated["empathyMessage"],
            "safetyFlag": validated["safetyFlag"],
            "safetyMessage": validated["safetyMessage"],
            "modelUsed": model,
        }
    except Exception as exc:  # noqa: BLE001 - 모든 실패를 폴백으로 통합 처리한다.
        print(f"[emotion-analysis] AI 분석 실패, 폴백으로 전환합니다: {exc}")
        return build_fallback_result(model)


# ---------------------------------------------------------------------------
# 화면 도우미
# ---------------------------------------------------------------------------
def esc(text: str | None) -> str:
    return html_lib.escape(text or "")


def format_display_date(iso_str: str) -> str:
    try:
        parsed = datetime.fromisoformat(iso_str)
        return parsed.strftime("%Y년 %m월 %d일 %H:%M")
    except ValueError:
        return iso_str


def emotion_badge_html(code: str) -> str:
    visual = EMOTION_VISUALS.get(code, EMOTION_VISUALS["OTHER"])
    label = PRIMARY_EMOTION_LABELS.get(code, "기타")
    return (
        f"<span class='emotion-badge' style='background:{visual['bg']};color:{visual['dot']};'>"
        f"{visual['emoji']} {label}</span>"
    )


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Gowun+Batang:wght@400;700&family=Noto+Sans+KR:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Noto Sans KR', 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
        }

        .stApp {
            background: #faf3e8;
        }

        [data-testid="stSidebar"] {
            background: #f3e9da;
            border-right: 1px solid #e4d5bf;
        }

        h1, h2, h3 {
            font-family: 'Gowun Batang', Georgia, serif !important;
            color: #3b2f27 !important;
            letter-spacing: 0.01em;
        }

        p, span, label, div {
            color: #3b2f27;
        }

        .stCaption, small {
            color: #786755 !important;
        }

        button[kind="primary"] {
            background: #b5482f !important;
            color: #fff9f5 !important;
            border: none !important;
            border-radius: 999px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.4rem !important;
        }
        button[kind="primary"]:hover {
            background: #96391f !important;
        }
        button[kind="secondary"] {
            background: transparent !important;
            color: #3b2f27 !important;
            border: 1.5px solid #e4d5bf !important;
            border-radius: 999px !important;
            font-weight: 600 !important;
        }
        button[kind="secondary"]:hover {
            background: #f3e9da !important;
        }

        .stTextArea textarea, .stTextInput input {
            background: #fffdf9 !important;
            border: 1.5px solid #e4d5bf !important;
            border-radius: 1rem !important;
            color: #3b2f27 !important;
        }

        [data-baseweb="select"] > div {
            background: #fffdf9 !important;
            border: 1.5px solid #e4d5bf !important;
            border-radius: 1rem !important;
        }

        .diary-card {
            background: #fffdf9;
            border: 1px solid #ecdfc9;
            border-radius: 1.25rem;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 8px 24px -8px rgba(59,47,39,0.18), 0 2px 6px -2px rgba(59,47,39,0.08);
            margin-bottom: 1rem;
            line-height: 1.8;
        }

        .emotion-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        .emotion-chip {
            display: inline-flex;
            margin-left: 0.4rem;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            background: #f3e9da;
            color: #6b5a4a;
        }

        .safety-notice {
            background: #fcede8;
            border: 1px solid #f0c9ba;
            color: #914a34;
            border-radius: 1rem;
            padding: 1rem 1.25rem;
            white-space: pre-line;
            margin-top: 0.75rem;
            line-height: 1.7;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_safety_notice(ai_message: str | None) -> None:
    ai_part = f"<div style='margin-bottom:0.5rem;font-weight:700;'>{esc(ai_message)}</div>" if ai_message else ""
    st.markdown(
        f"<div class='safety-notice'>{ai_part}<div>{esc(SAFETY_RESOURCES_TEXT).replace(chr(10), '<br>')}</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 화면: 오늘의 일기 작성 (FR-1, FR-2, FR-3, FR-4)
# ---------------------------------------------------------------------------
def render_write_page() -> None:
    st.markdown("## ✍️ 오늘의 일기")
    st.caption("오늘 있었던 일을 편하게 적어보세요. AI가 당신의 마음을 읽고 공감의 말을 건네줄게요.")

    if "write_key_version" not in st.session_state:
        st.session_state.write_key_version = 0

    content = st.text_area(
        "오늘 하루는 어땠나요?",
        height=220,
        placeholder="오늘 있었던 일, 그때 느꼈던 감정을 자유롭게 적어보세요...",
        key=f"write_content_{st.session_state.write_key_version}",
    )

    length = len(content or "")
    counter_color = "#b5482f" if length > MAX_CONTENT_LENGTH else "#786755"
    st.markdown(
        f"<div style='text-align:right;color:{counter_color};font-size:0.85rem;'>"
        f"{length:,} / {MAX_CONTENT_LENGTH:,}자</div>",
        unsafe_allow_html=True,
    )

    submitted = st.button("저장하고 마음 나누기", type="primary", use_container_width=True)

    if submitted:
        error = validate_diary_content(content)
        if error:
            st.error(error)
            return

        with st.spinner("AI가 당신의 마음을 읽고 있어요..."):
            entry_id = create_diary_entry(content)
            result = analyze_emotion(content)
            save_emotion_analysis(entry_id, result)

        st.session_state.write_key_version += 1
        st.session_state.selected_id = entry_id
        st.session_state.view = "detail"
        st.session_state.edit_mode = False
        st.rerun()


# ---------------------------------------------------------------------------
# 화면: 지난 일기 목록 (FR-5, FR-9, FR-12)
# ---------------------------------------------------------------------------
def render_entry_card(entry: dict) -> None:
    analysis = entry["emotion_analysis"]
    preview = entry["content"].strip().replace("\n", " ")
    preview = preview[:50] + ("…" if len(preview) > 50 else "")
    date_str = format_display_date(entry["created_at"])

    if analysis:
        badge_html = emotion_badge_html(analysis["primary_emotion"])
    else:
        badge_html = "<span class='emotion-badge' style='background:#e9e2d8;color:#8a7a6b;'>분석 중</span>"

    st.markdown(
        f"""
        <div class="diary-card">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
            <span style="color:#786755;font-size:0.85rem;">{date_str}</span>
            {badge_html}
          </div>
          <div>{esc(preview) or '(내용 없음)'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("자세히 보기", key=f"view_{entry['id']}"):
        st.session_state.selected_id = entry["id"]
        st.session_state.view = "detail"
        st.session_state.edit_mode = False
        st.rerun()


def render_list_page() -> None:
    st.markdown("## 📚 지난 일기")

    label_to_code = {"전체": None}
    label_to_code.update({label: code for code, label in PRIMARY_EMOTION_LABELS.items()})

    col1, col2 = st.columns([1, 2])
    with col1:
        selected_label = st.selectbox("감정 필터", list(label_to_code.keys()))
    with col2:
        keyword = st.text_input("검색어", placeholder="일기 내용에서 검색해보세요")

    entries = list_diary_entries(emotion=label_to_code[selected_label], keyword=keyword)

    if not entries:
        st.info("아직 기록된 일기가 없어요. '오늘의 일기'에서 첫 기록을 남겨보세요.")
        return

    for entry in entries:
        render_entry_card(entry)


# ---------------------------------------------------------------------------
# 화면: 일기 상세보기 / 수정 / 재분석 / 삭제 (FR-6, FR-7, FR-8, FR-10)
# ---------------------------------------------------------------------------
def render_delete_control(entry_id: str) -> None:
    confirm_key = f"confirm_delete_{entry_id}"
    if st.session_state.get(confirm_key):
        st.warning("정말 삭제할까요? 이 작업은 되돌릴 수 없어요.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("네, 삭제합니다", key=f"confirm_yes_{entry_id}", type="primary"):
                delete_diary_entry(entry_id)
                st.session_state.view = "list"
                st.session_state._pending_nav = "📚 지난 일기"
                st.session_state.selected_id = None
                st.session_state.pop(confirm_key, None)
                st.rerun()
        with c2:
            if st.button("취소", key=f"confirm_no_{entry_id}"):
                st.session_state[confirm_key] = False
                st.rerun()
    else:
        if st.button("🗑️ 삭제", key=f"delete_{entry_id}"):
            st.session_state[confirm_key] = True
            st.rerun()


def render_edit_form(entry: dict) -> None:
    new_content = st.text_area(
        "일기 내용 수정",
        value=entry["content"],
        height=200,
        key=f"edit_content_{entry['id']}",
    )
    reanalyze = st.checkbox("수정 후 다시 분석하기", value=True, key=f"edit_reanalyze_{entry['id']}")

    length = len(new_content or "")
    st.caption(f"{length:,} / {MAX_CONTENT_LENGTH:,}자")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("저장", type="primary", key=f"save_edit_{entry['id']}"):
            error = validate_diary_content(new_content)
            if error:
                st.error(error)
                return
            update_diary_content(entry["id"], new_content)
            if reanalyze:
                with st.spinner("AI가 다시 분석하고 있어요..."):
                    result = analyze_emotion(new_content)
                    save_emotion_analysis(entry["id"], result)
            st.session_state.edit_mode = False
            st.rerun()
    with c2:
        if st.button("취소", key=f"cancel_edit_{entry['id']}"):
            st.session_state.edit_mode = False
            st.rerun()


def render_detail_page() -> None:
    entry_id = st.session_state.get("selected_id")

    if st.button("← 목록으로 돌아가기"):
        st.session_state.view = "list"
        st.session_state._pending_nav = "📚 지난 일기"
        st.session_state.selected_id = None
        st.session_state.edit_mode = False
        st.rerun()

    entry = get_diary_entry_by_id(entry_id) if entry_id else None
    if entry is None:
        st.error("해당 일기를 찾을 수 없어요.")
        return

    st.markdown(
        f"<div style='color:#786755;font-size:0.9rem;margin:0.5rem 0;'>{format_display_date(entry['created_at'])}</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.get("edit_mode"):
        render_edit_form(entry)
    else:
        st.markdown(
            f"<div class='diary-card'>{esc(entry['content']).replace(chr(10), '<br>')}</div>",
            unsafe_allow_html=True,
        )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("✏️ 수정하기", key=f"edit_{entry['id']}"):
                st.session_state.edit_mode = True
                st.rerun()
        with col_b:
            if st.button("🔄 다시 분석하기", key=f"reanalyze_{entry['id']}"):
                with st.spinner("AI가 다시 분석하고 있어요..."):
                    result = analyze_emotion(entry["content"])
                    save_emotion_analysis(entry["id"], result, increment_retry=True)
                st.rerun()
        with col_c:
            render_delete_control(entry["id"])

    st.markdown("### 🤍 AI의 공감")

    analysis = entry["emotion_analysis"]
    if analysis is None:
        st.info("아직 분석 결과가 없어요.")
        return

    if analysis["is_stale"]:
        st.warning("일기 내용이 수정되어 이 분석은 이전 내용을 기준으로 작성되었어요. '다시 분석하기'를 눌러보세요.")

    if analysis["status"] == "FAILED_FALLBACK":
        st.markdown(
            "<div style='color:#786755;font-size:0.85rem;margin-bottom:0.5rem;'>"
            "지금은 AI가 마음을 온전히 읽어드리지 못했어요.</div>",
            unsafe_allow_html=True,
        )

    badge_html = emotion_badge_html(analysis["primary_emotion"])
    chips_html = "".join(f"<span class='emotion-chip'>{esc(s)}</span>" for s in analysis["secondary_emotions"])

    st.markdown(
        f"""
        <div class="diary-card">
          <div style="margin-bottom:0.75rem;">{badge_html}{chips_html}</div>
          <div>{esc(analysis['empathy_message'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analysis["safety_flag"]:
        render_safety_notice(analysis.get("safety_message"))


# ---------------------------------------------------------------------------
# 화면: 월별 감정 통계 (FR-11)
# ---------------------------------------------------------------------------
def render_stats_page() -> None:
    st.markdown("## 📊 감정 통계")
    st.caption("한 달 동안 어떤 감정을 가장 많이 느꼈는지 살펴보세요.")

    today = datetime.now()
    year, month = today.year, today.month
    options = []
    for _ in range(12):
        options.append((year, month))
        month -= 1
        if month == 0:
            month, year = 12, year - 1

    def month_label(pair):
        y, m = pair
        return f"{y}년 {m}월"

    selected = st.selectbox("조회할 월", options, format_func=month_label)
    year, month = selected
    start = datetime(year, month, 1)
    end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)

    counts, total = get_emotion_stats(start.isoformat(), end.isoformat())

    if total == 0:
        st.info(f"{month_label(selected)}에는 기록된 일기가 없어요.")
        return

    st.markdown(f"**{month_label(selected)} 총 {total}개의 일기**")

    for code in PRIMARY_EMOTIONS:
        count = counts[code]
        pct = (count / total * 100) if total else 0
        visual = EMOTION_VISUALS[code]
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:0.6rem;">
              <div style="width:70px;flex-shrink:0;">{visual['emoji']} {PRIMARY_EMOTION_LABELS[code]}</div>
              <div style="flex:1;background:#f3e9da;border-radius:999px;height:14px;overflow:hidden;">
                <div style="width:{pct:.1f}%;background:{visual['dot']};height:100%;"></div>
              </div>
              <div style="width:32px;text-align:right;color:#6b5a4a;">{count}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 메인 라우팅
# ---------------------------------------------------------------------------
NAV_OPTIONS = ["✍️ 오늘의 일기", "📚 지난 일기", "📊 감정 통계"]
NAV_TO_VIEW = {
    "✍️ 오늘의 일기": "write",
    "📚 지난 일기": "list",
    "📊 감정 통계": "stats",
}


def main() -> None:
    st.set_page_config(page_title="AI 공감 다이어리", page_icon="📔", layout="centered")
    inject_css()
    init_db()

    st.session_state.setdefault("view", "write")
    st.session_state.setdefault("selected_id", None)
    st.session_state.setdefault("edit_mode", False)
    st.session_state.setdefault("nav_radio", NAV_OPTIONS[0])

    # 위젯이 이미 인스턴스화된 뒤에는 session_state[key]를 직접 바꿀 수 없으므로,
    # 라디오를 렌더링하기 전인 지금 대기 중인 내비게이션 변경을 먼저 적용한다.
    pending_nav = st.session_state.pop("_pending_nav", None)
    if pending_nav:
        st.session_state.nav_radio = pending_nav

    with st.sidebar:
        st.markdown("### 📔 AI 공감 다이어리")
        st.caption("오늘의 마음을 기록하고, 위로받아요.")
        nav = st.radio("이동", NAV_OPTIONS, key="nav_radio", label_visibility="collapsed")

        if not os.environ.get("OPENAI_API_KEY"):
            st.warning("OPENAI_API_KEY가 설정되어 있지 않아 AI 분석 없이 폴백 메시지만 표시돼요.")

    # 사이드바 내비게이션을 사용자가 실제로 클릭해 값이 바뀐 경우에만 화면을 전환한다.
    # (상세보기 화면은 목록에서 "자세히 보기"를 눌러 들어오므로 라디오 값과 무관하게 유지되어야 한다.)
    if "_prev_nav" not in st.session_state:
        st.session_state._prev_nav = nav
    elif nav != st.session_state._prev_nav:
        st.session_state._prev_nav = nav
        st.session_state.view = NAV_TO_VIEW[nav]
        st.session_state.selected_id = None
        st.session_state.edit_mode = False

    view = st.session_state.view
    if view == "write":
        render_write_page()
    elif view == "list":
        render_list_page()
    elif view == "stats":
        render_stats_page()
    elif view == "detail":
        render_detail_page()
    else:
        render_write_page()


if __name__ == "__main__":
    main()
