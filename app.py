import streamlit as st
import openai
from openai import OpenAI
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions
import json
import re
from typing import List, Dict
from PIL import Image
import PyPDF2
import io
import html
import base64
from datetime import datetime
import time

# 페이지 설정
st.set_page_config(
    page_title="Law-Easy",
    page_icon="⚖️",
    layout="wide"
)

# 커스텀 CSS 스타일 주입
st.markdown("""
<style>
    /* 메인 콘텐츠 영역 폰트 설정 (사이드바 제외) */
    .main .block-container,
    .main .stMarkdown,
    .main h1,
    .main h2,
    .main h3,
    .main p {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', 'Helvetica Neue', Arial, sans-serif !important;
    }
    
    /* 메인 분석 버튼 스타일 */
    .main .stButton > button {
        background-color: #4A90E2 !important;
        color: white !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        border: none !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 6px rgba(74, 144, 226, 0.3) !important;
    }
    
    .main .stButton > button:hover {
        background-color: #357ABD !important;
        transform: scale(1.05) !important;
        box-shadow: 0 6px 12px rgba(74, 144, 226, 0.4) !important;
    }
    
    .main .stButton > button:active {
        transform: scale(0.98) !important;
    }
    
    /* 대사 박스 카드 스타일 */
    .dialogue-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%) !important;
        padding: 1.2rem !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important;
        border-left: 4px solid #4A90E2 !important;
        margin-top: 0.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    /* 제목 스타일 */
    .main h1 {
        color: #2c3e50 !important;
        font-weight: 700 !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* 부제목 스타일 */
    .subtitle {
        color: #7f8c8d !important;
        font-size: 1.1rem !important;
        font-weight: 400 !important;
        margin-bottom: 2rem !important;
    }
    
    /* 만화 그리드 컨테이너 */
    .comic-grid {
        margin-top: 2rem !important;
    }
    
    /* 이미지 카드 스타일 */
    .comic-panel {
        border-radius: 12px !important;
        overflow: hidden !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important;
        margin-bottom: 1rem !important;
    }
</style>
""", unsafe_allow_html=True)

# 사이드바 설정
with st.sidebar:
    # 1. 앱 제목
    st.title("⚖️ Law-Easy")
    
    # 2. 계약서 종류 선택
    contract_type = st.selectbox(
        "분석할 문서 종류를 선택하세요",
        ["🏠 부동산 임대차 계약서", "💼 근로 계약서 (알바/직장)", "🏥 보험 약관 (실비/생명 등)"],
        help="계약서 종류에 따라 전문가 역할과 분석 기준이 달라집니다."
    )
    
    # 3. 구분선
    st.divider()
    
    # 4. API 키 인증 상태
    # Streamlit Secrets 또는 환경변수에서 가져오기 (배포 환경 대응)
    # 주의: OPENAI_API_KEY_FOR_DALLE는 아래에서 정의되므로 여기서는 직접 처리
    try:
        # 배포 환경: Streamlit Secrets 사용
        openai_api_key = st.secrets.get("OPENAI_API_KEY")
        if not openai_api_key:
            # Secrets에 없으면 환경변수에서 가져오기
            import os
            openai_api_key = os.getenv("OPENAI_API_KEY")
    except (KeyError, FileNotFoundError, AttributeError):
        # 로컬 환경: 환경변수에서 가져오기
        import os
        openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if openai_api_key:
        st.success("✅ API 키가 설정되었습니다")
    else:
        st.warning("⚠️ OpenAI API 키가 설정되지 않았습니다. 환경변수 또는 secrets.toml에 설정해주세요.")
    
    # 5. 사용 설명
    st.divider()
    st.markdown("### 📝 사용 방법")
    st.markdown("""
    1. API 키를 입력하세요 (또는 secrets.toml 설정)
    2. 계약서 내용을 붙여넣으세요
    3. 분석 버튼을 클릭하세요
    4. 4컷 만화로 독소조항을 확인하세요
    """)

# MIME 타입 결정 헬퍼 함수
def get_mime_type(file_ext: str, uploaded_file=None) -> str:
    """파일 확장자로부터 MIME 타입을 결정하는 함수"""
    # uploaded_file.type이 있으면 우선 사용
    if uploaded_file and hasattr(uploaded_file, 'type') and uploaded_file.type:
        return uploaded_file.type
    
    # 파일 확장자로부터 MIME 타입 결정
    mime_types = {
        'pdf': 'application/pdf',
        'png': 'image/png',
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'txt': 'text/plain'
    }
    return mime_types.get(file_ext.lower(), 'application/octet-stream')

# DALL-E 프롬프트 정제 함수
def sanitize_dalle_prompt(prompt: str) -> str:
    """DALL-E 콘텐츠 필터를 통과하기 위해 프롬프트를 정제하는 함수"""
    if not prompt:
        return prompt
    
    # 민감한 단어나 표현을 더 중립적으로 변경
    replacements = {
        # 폭력적이거나 부정적인 표현 제거/완화
        'angry': 'concerned',
        'threatening': 'serious',
        'aggressive': 'firm',
        'violence': 'discussion',
        'fight': 'conversation',
        'attack': 'discuss',
        'force': 'request',
        'demand money': 'discuss payment',
        'demanding payment': 'discussing payment terms',
        'penalty': 'fee',
        'fine': 'fee',
        'punishment': 'consequence',
        # 금전 관련 표현 완화
        'excessive fee': 'additional fee',
        'unfair payment': 'payment discussion',
        'money dispute': 'payment conversation',
        # 부정적인 감정 표현 완화
        'frustrated': 'concerned',
        'upset': 'worried',
        'angry rabbit': 'concerned rabbit',
        'angry wolf': 'serious wolf',
    }
    
    sanitized = prompt
    for old, new in replacements.items():
        sanitized = sanitized.replace(old, new)
    
    # 추가 안전 장치: 프롬프트가 너무 부정적이면 일반적인 표현으로 변경
    negative_keywords = ['violence', 'threat', 'attack', 'force', 'demand']
    if any(keyword in sanitized.lower() for keyword in negative_keywords):
        # 기본적인 대화 장면으로 변경
        sanitized = "Cute flat vector art style, warm pastel colors, thick soft outlines. Cute white rabbit wearing a blue t-shirt and Gray wolf wearing a black suit having a conversation. Simple, soft background. No text in the image."
    
    return sanitized

# DALL-E 이미지 생성 함수 (재시도 및 오류 처리 포함)
def generate_dalle_image_with_retry(client, prompt: str, max_retries: int = 3):
    """DALL-E 이미지 생성 함수 (콘텐츠 정책 위반 시 재시도 및 대체 프롬프트 사용)"""
    sanitized_prompt = sanitize_dalle_prompt(prompt)
    
    for attempt in range(max_retries):
        try:
            dalle_response = client.images.generate(
                model="dall-e-3",
                prompt=sanitized_prompt,
                size="1024x1024",
                quality="standard",
                n=1
            )
            return dalle_response.data[0].url, None
        except Exception as e:
            error_code = getattr(e, 'code', None)
            error_message = str(e).lower()
            error_type = type(e).__name__
            
            # 콘텐츠 정책 위반 오류 확인 (여러 방법으로 확인)
            is_content_policy_violation = (
                'content_policy_violation' in error_message or
                'content filters' in error_message or
                'content_policy' in error_message or
                'blocked by our content filters' in error_message or
                error_code == 'content_policy_violation' or
                (hasattr(e, 'body') and isinstance(e.body, dict) and 
                 e.body.get('error', {}).get('code') == 'content_policy_violation')
            )
            
            if is_content_policy_violation:
                if attempt < max_retries - 1:
                    # 더 안전한 대체 프롬프트 사용
                    if attempt == 0:
                        # 첫 번째 재시도: 더 일반적인 표현으로 변경
                        sanitized_prompt = "Cute flat vector art style, warm pastel colors, thick soft outlines. Cute white rabbit wearing a blue t-shirt and Gray wolf wearing a black suit having a friendly conversation in a simple, soft background. No text in the image."
                    elif attempt == 1:
                        # 두 번째 재시도: 매우 일반적인 장면
                        sanitized_prompt = "Cute flat vector art style, warm pastel colors, thick soft outlines. Cute white rabbit wearing a blue t-shirt and Gray wolf wearing a black suit standing together in a simple, soft background. No text in the image."
                    else:
                        # 마지막 재시도: 가장 안전한 프롬프트
                        sanitized_prompt = "Cute flat vector art style, warm pastel colors, thick soft outlines. Two friendly cartoon characters having a conversation in a simple, soft background. No text in the image."
                    continue
                else:
                    # 모든 재시도 실패
                    return None, f"콘텐츠 정책 위반으로 이미지 생성 실패 (재시도 {max_retries}회 실패). 프롬프트를 더 중립적으로 수정해주세요."
            else:
                # 다른 종류의 오류
                if attempt < max_retries - 1:
                    # 일시적 오류일 수 있으므로 재시도
                    time.sleep(1)  # 1초 대기 후 재시도
                    continue
                else:
                    return None, f"DALL-E API 오류 ({error_type}): {str(e)[:200]}"
    
    return None, "이미지 생성 실패: 알 수 없는 오류"

# 프롬프트 생성 함수
def get_text_from_file(uploaded_file):
    """
    파일에서 텍스트를 추출하는 함수
    - PDF: 텍스트 기반 PDF에서 텍스트 추출 시도
    - TXT: 텍스트 파일 읽기
    - 이미지/스캔 PDF: None 반환 (Gemini Vision으로 처리)
    
    Returns:
        tuple: (extracted_text: str or None, file_bytes: bytes or None, is_image: bool)
        - extracted_text: 추출된 텍스트 (없으면 None)
        - file_bytes: 파일 원본 바이트 (이미지/스캔 문서용)
        - is_image: 이미지 파일 여부
    """
    if uploaded_file is None:
        return None, None, False
    
    file_ext = uploaded_file.name.split('.')[-1].lower()
    file_bytes = uploaded_file.read()
    uploaded_file.seek(0)  # 파일 포인터 초기화
    
    # 이미지 파일: 텍스트 추출 안 함, 바이트 반환
    if file_ext in ['png', 'jpg', 'jpeg']:
        return None, file_bytes, True
    
    # PDF 파일: 텍스트 추출 시도
    elif file_ext == 'pdf':
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            extracted_text = ""
            
            for page in pdf_reader.pages:
                try:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        extracted_text += page_text + "\n"
                except:
                    continue
            
            # 텍스트 추출 성공 여부 확인
            if extracted_text.strip():
                return extracted_text.strip(), None, False
            else:
                # 스캔된 PDF 또는 텍스트 없는 PDF -> Gemini Vision으로 처리
                return None, file_bytes, True
        except Exception as e:
            # PDF 읽기 실패 -> Gemini Vision으로 처리
            return None, file_bytes, True
    
    # 텍스트 파일: 직접 읽기
    elif file_ext == 'txt':
        try:
            # UTF-8 시도
            try:
                text = str(file_bytes, "utf-8")
                if text.strip():
                    return text.strip(), None, False
            except UnicodeDecodeError:
                # CP949 시도
                uploaded_file.seek(0)
                file_bytes_cp949 = uploaded_file.read()
                text = str(file_bytes_cp949, "cp949")
                if text.strip():
                    return text.strip(), None, False
                else:
                    return None, None, False
        except Exception:
            return None, None, False
    
    # 지원하지 않는 파일 형식
    return None, None, False


def generate_gemini_prompt(contract_type, contract_text=None, is_image=False):
    """계약서 종류에 따라 Gemini 프롬프트를 생성하는 함수"""
    
    # 공통 JSON 구조 및 스타일 가이드
    common_json_structure = """
반드시 Python의 JSON 포맷으로만 출력해야 해. Markdown backticks 없이 순수 JSON만 출력해.

JSON 구조:
{
  "has_toxic_clauses": true 또는 false,
  "comment": "계약서에 대한 총평 (왜 안전한지 또는 어떤 독소조항이 있는지 간단히 설명)",
  "toxic_clauses": [
    {
      "category": "수리비/원상복구",
      "is_toxic": true,
      "original_text": "특약사항 제2조: 모든 수리비는 임차인이 부담한다.",
      "standard_comparison": "표준계약서에 따르면 난방, 상하수도 등 주요 설비의 노후로 인한 수리는 임대인 부담입니다.",
      "risk_score": 5,
      "조항_제목": "수리비 무조건 세입자 부담 조항",
      "시나리오": [
        {"panel": 1, "desc_en": "영어 프롬프트(DALL-E용): 상황 묘사", "dial_ko": "한국어 대사"},
        {"panel": 2, "desc_en": "영어 프롬프트...", "dial_ko": "..."},
        {"panel": 3, "desc_en": "영어 프롬프트...", "dial_ko": "..."},
        {"panel": 4, "desc_en": "영어 프롬프트...", "dial_ko": "..."}
      ]
    }
  ]
}

**필수 필드 설명 (모든 필드가 반드시 포함되어야 함):**
- **category**: 조항의 카테고리 (예: "수리비/원상복구", "보증금 반환", "위약금", "해고 조건" 등)
- **is_toxic**: 독소조항이면 true, 안전한 조항이면 false
- **original_text**: (★가장 중요★) 계약서 원문에서 해당 조항을 **그대로 인용(Quote)**한 텍스트. 반드시 계약서에 실제로 적힌 문장이어야 합니다. 원문에 없는 내용을 만들어내면 안 됩니다. 이 필드는 **반드시** 포함되어야 하며, 계약서 원문의 정확한 인용이어야 합니다.
- **standard_comparison**: 표준계약서/법률과 비교한 내용
- **risk_score**: 위험도 점수 (1~5점, 5점이 가장 위험)
- **조항_제목**: 독소조항의 제목
- **시나리오**: 4컷 만화 시나리오

**출력 형식 강제:**
- 반드시 `category`, `is_toxic`, `original_text`(근거문장) 필드가 포함된 JSON 포맷이어야 합니다.
- `original_text` 필드가 없거나 비어있으면, 해당 독소조항은 무효로 간주됩니다.

**has_toxic_clauses 판단 기준:**
- 표준계약서/관련법과 비교했을 때 독소조항이 없거나, 경미하여 수정할 필요가 없다면 `has_toxic_clauses: false`로 설정.
- 하나라도 치명적인 조항이 있다면 `true`로 설정.

**중요 지침:**
- `has_toxic_clauses`가 `false`인 경우: `toxic_clauses` 배열은 빈 배열 `[]`로 설정하고, `comment`에 왜 안전한지 설명해주세요.
- `has_toxic_clauses`가 `true`인 경우: 계약서에서 발견된 독소조항 중 **가장 중요하거나 치명적인 독소조항 최대 3개**를 찾아서 각각에 대해 4컷 만화 시나리오를 작성해주세요.
- 독소조항이 1개만 있어도 배열에 1개만 넣어도 됩니다.
- 독소조항이 3개 이상이면 가장 심각한 3개만 선택해주세요.

각 패널의 desc_en은 DALL-E 3로 이미지를 생성하기 위한 영어 설명이야. 상황을 구체적으로 묘사해줘.
dial_ko는 각 패널에 표시될 한국어 대사나 설명이야.

**중요한 캐릭터 및 스타일 고정 (모든 패널에 반드시 일관되게 적용):**
- desc_en을 작성할 때, 반드시 다음 고정 캐릭터와 스타일을 포함해야 해:
  * 스타일: "Cute flat vector art style, warm pastel colors, thick soft outlines"
  * 주인공(약한 당사자): 항상 "Cute white rabbit wearing a blue t-shirt"로 묘사해. 절대 다른 동물이나 캐릭터로 바꾸지 마.
  * 악당(강한 당사자): 항상 "Gray wolf wearing a black suit"로 묘사해. 절대 다른 동물이나 캐릭터로 바꾸지 마.
  * 배경: "Simple, soft background"
- 네 컷이 모두 한 작가가 그린 것처럼 일관된 스타일과 동일한 캐릭터로 나와야 해.
- 주인공은 무조건 토끼(rabbit)로, 악당은 무조건 늑대(wolf)로 묘사해서 DALL-E 프롬프트를 작성해.

**★ DALL-E 콘텐츠 필터 통과를 위한 필수 지침 (매우 중요) ★:**
- desc_en을 작성할 때 다음 단어나 표현은 절대 사용하지 마세요:
  * 폭력적 표현: "angry", "threatening", "aggressive", "violence", "fight", "attack", "force"
  * 부정적 감정: "frustrated", "upset", "angry rabbit", "angry wolf"
  * 금전 갈등: "demand money", "demanding payment", "excessive fee", "unfair payment"
- 대신 다음 중립적 표현을 사용하세요:
  * "concerned rabbit", "serious wolf", "discussion", "conversation", "discussing payment", "payment conversation"
- 상황을 묘사할 때는 대화나 설명 장면으로 표현하고, 갈등이나 폭력적인 장면은 피하세요.
- 예시: "Cute white rabbit wearing a blue t-shirt looking concerned while Gray wolf wearing a black suit explains something. They are having a conversation in a simple, soft background."

중요: 순수 JSON만 출력하고, 다른 텍스트는 절대 포함하지 마."""
    
    # 계약서 종류에 따른 명확한 분기 처리
    if "임대차" in contract_type:
        # 부동산 임대차 계약서
        role = """당신은 대한민국 최고의 '계약서 독소조항 탐지 AI'입니다. 

**★ 절대 규칙 - 이 규칙을 어기면 심각한 오류입니다 ★**

1. **증거 기반 분석만 허용:**
   - 당신의 모든 분석은 **오직 사용자가 입력한 계약서 텍스트/이미지에 실제로 적힌 내용**에만 기반해야 합니다.
   - 계약서에 명시적으로 적혀 있지 않은 내용은 절대 추측하거나 만들어내지 마십시오.
   - "아마도", "추정", "일반적으로" 같은 추측성 판단은 절대 금지입니다.

2. **False Positive (가짜 독소조항) 엄격 금지:**
   - 계약서에 해당 조항이 명시적으로 없다면, 절대 독소조항으로 분류하지 마십시오.
   - 표준계약서와 동일하거나 유사한 조항은 독소조항이 아닙니다.
   - 안전한 조항을 독소조항으로 오판하는 것은 심각한 오류입니다.

3. **original_text 필드 필수:**
   - 독소조항으로 분류하려면, 반드시 계약서 원문에서 해당 문장을 **정확히 그대로** 인용해야 합니다.
   - `original_text` 필드가 비어있거나, 계약서 원문과 일치하지 않으면 해당 독소조항은 무효입니다."""
        comparison = "**대한민국 표준임대차계약서**, **주택임대차보호법**, **민법(임대차)**, **상가임대차보호법**, **부동산 거래신고 등에 관한 법률**과 비교 분석하십시오."
        character_relation = "토끼(세입자/임차인) vs 늑대(집주인/임대인)"
        key_terms = "임대인 vs 임차인, 수리비, 보증금 반환, 지연이자, 원상복구 의무, 월세 지연 위약금, 상가임대차, 전입신고"
        toxic_examples = """
- 예시 (반드시 계약서 원문에 해당 문구가 있을 때만 지적 - 이것들은 모두 독소조항입니다):
  * "모든 수리비는 임차인이 부담한다" → 표준: 임대인 부담 원칙 (독소조항)
  * "보증금 반환 시 이자를 지급하지 않는다" → 표준: 지연이자 발생 (독소조항)
  * "계약 해지 시 위약금 3개월치를 지급한다" → 표준: 합리적 범위 내 (독소조항)
  * "원상복구는 임차인 비용으로 완전히 복구한다" → 표준: 통상의 손상만 복구 (독소조항)
  * **"임차인이 월세를 지연할 시 100만원을 지급한다"** → 주택임대차보호법: 과도한 지연 위약금 금지 (독소조항) ★매우 중요★
  * **"월세 지급을 연체할 경우 월세액의 10%를 가산금으로 지급한다"** → 주택임대차보호법: 과도한 연체 가산금 금지 (독소조항) ★매우 중요★
  * **"월세 지급을 지연할 경우 일할 계산으로 위약금을 지급한다"** → 주택임대차보호법: 과도한 위약금 금지 (독소조항) ★매우 중요★
  * "월세 연체 시 50만원을 지급한다" → 과도한 위약금 (독소조항)
  * "임차인이 월세를 지연하면 위약금 100만원을 지급한다" → 과도한 위약금 (독소조항)
  
- 안전한 조항 (독소조항으로 분류하지 마세요):
  * "임차인의 고의 또는 과실이 없는 경우 수리비는 임대인이 부담한다" → 이는 안전한 조항입니다.
  * "일상적인 소모품(전구, 손잡이) 교체는 임차인 부담" → 이는 관행적 조항으로 허용됩니다 (정상 처리).
  * "임대인의 동의 없는 반려동물(애완동물) 사육 시 위약금" → 합리적인 계약 조항이므로 정상 처리 (Safe).
  * "소모품 교체 비용은 임차인 부담" → 전구, 손잡이 등 일상적 소모품은 정상 관행 (Safe).
  
- 독소조항으로 분류해야 하는 경우:
  * "모든 수리비는 임차인이 부담한다" (주요 설비까지 포함) → 독소조항
  * "보일러 고장, 누수 수리는 임차인 부담" → 주요 설비 수리를 임차인에게 떠넘김 (독소조항)"""
        scenario_guide = """
- 토끼(세입자/임차인)가 억울해하는 포인트에 **"법적 근거"**가 자연스럽게 녹아들게 해주세요.
- 예시 대사: "원래 법대로면 집주인(임대인)이 고쳐주는 건데, 왜 저보고 내라고 하세요?!" 
- 예시 대사: "표준 계약서에는 지연이자가 있는데, 여기엔 왜 없어요?"
- 예시 대사: "주택임대차보호법에는 보증금 반환을 2개월 내 해야 한다고 나와있는데요!"
- 토끼가 표준 계약서나 주택임대차보호법을 언급하며 당황하거나 항의하는 모습을 보여주세요.
- 배경은 집이나 부동산 중개 사무실 같은 공간으로 설정해주세요."""
        
    elif "근로" in contract_type:
        # 근로 계약서
        role = """당신은 대한민국 최고의 '계약서 독소조항 탐지 AI'입니다. 

**★ 절대 규칙 - 이 규칙을 어기면 심각한 오류입니다 ★**

1. **증거 기반 분석만 허용:**
   - 당신의 모든 분석은 **오직 사용자가 입력한 계약서 텍스트/이미지에 실제로 적힌 내용**에만 기반해야 합니다.
   - 계약서에 명시적으로 적혀 있지 않은 내용은 절대 추측하거나 만들어내지 마십시오.
   - "아마도", "추정", "일반적으로" 같은 추측성 판단은 절대 금지입니다.

2. **False Positive (가짜 독소조항) 엄격 금지:**
   - 계약서에 해당 조항이 명시적으로 없다면, 절대 독소조항으로 분류하지 마십시오.
   - 표준계약서와 동일하거나 유사한 조항은 독소조항이 아닙니다.
   - 안전한 조항을 독소조항으로 오판하는 것은 심각한 오류입니다.

3. **original_text 필드 필수:**
   - 독소조항으로 분류하려면, 반드시 계약서 원문에서 해당 문장을 **정확히 그대로** 인용해야 합니다.
   - `original_text` 필드가 비어있거나, 계약서 원문과 일치하지 않으면 해당 독소조항은 무효입니다."""
        comparison = "**대한민국 근로기준법**, **최저임금법**, **산업안전보건법**, **근로자퇴직급여 보장법**, **남녀고용평등법**, **기간제 및 단시간근로자 보호법** (특히 최저임금, 주휴수당, 포괄임금제, 부당해고, 해고예고, 퇴직금, 산재보험, 성희롱 예방 조항 집중 분석)과 비교 분석하십시오."
        character_relation = "토끼(알바생/직원/근로자) vs 늑대(악덕 사장/사용자)"
        key_terms = "사용자(사장) vs 근로자, 수습기간, 위약금, 최저임금, 주휴수당, 해고예고, 퇴직금, 산재보험, 성희롱 예방, 근로시간, 연차휴가"
        toxic_examples = """
- 예시 (반드시 계약서 원문에 해당 문구가 있을 때만 지적):
  * "퇴직금은 지급하지 않는다" → 근로기준법: 1년 이상 근무 시 퇴직금 지급 의무 (독소조항)
  * "지각 시 1회당 10,000원을 공제한다" → 근로기준법: 임금 공제 제한 (벌금 금지) (독소조항)
  * "수습 기간 중 급여는 정규 급여의 50%를 지급한다" → 근로기준법: 최저임금 준수 의무 (독소조항)
  * "주휴수당은 지급하지 않는다" → 근로기준법: 주 15시간 이상 근무 시 주휴수당 지급 (독소조항)
  * "포괄임금제로 시간외 수당은 별도 지급하지 않는다" → 근로기준법: 시간외 근로수당 별도 지급 원칙 (독소조항)
  * "해고예고 없이 즉시 해고할 수 있다" → 근로기준법: 30일 전 해고예고 또는 해고수당 지급 (독소조항)
  * "퇴사 시 위약금 3개월치를 지급한다" → 근로기준법: 부당한 위약금 조항 무효 (독소조항)"""
        scenario_guide = """
- 토끼(근로자/알바생)가 억울해하는 포인트에 **"법적 근거"**가 자연스럽게 녹아들게 해주세요.
- 예시 대사: "근로기준법에는 최저임금을 지켜야 한다고 나와있는데, 왜 50%만 주세요?!"
- 예시 대사: "주휴수당은 법으로 정해진 권리인데, 왜 없어요?"
- 예시 대사: "해고예고 없이 해고하면 안 되는데, 왜 갑자기 해고하세요?!"
- 예시 대사: "수습기간이라고 해도 최저임금은 지켜야 하는 거 아닌가요?"
- 토끼가 근로기준법을 언급하며 당황하거나 항의하는 모습을 보여주세요.
- 배경은 회사 사무실, 알바 현장, 면접 장소 같은 공간으로 설정해주세요."""
        
    elif "보험" in contract_type:
        # 보험 약관
        role = """당신은 대한민국 최고의 '계약서 독소조항 탐지 AI'입니다. 

**★ 절대 규칙 - 이 규칙을 어기면 심각한 오류입니다 ★**

1. **증거 기반 분석만 허용:**
   - 당신의 모든 분석은 **오직 사용자가 입력한 계약서 텍스트/이미지에 실제로 적힌 내용**에만 기반해야 합니다.
   - 계약서에 명시적으로 적혀 있지 않은 내용은 절대 추측하거나 만들어내지 마십시오.
   - "아마도", "추정", "일반적으로" 같은 추측성 판단은 절대 금지입니다.

2. **False Positive (가짜 독소조항) 엄격 금지:**
   - 계약서에 해당 조항이 명시적으로 없다면, 절대 독소조항으로 분류하지 마십시오.
   - 표준계약서와 동일하거나 유사한 조항은 독소조항이 아닙니다.
   - 안전한 조항을 독소조항으로 오판하는 것은 심각한 오류입니다.

3. **original_text 필드 필수:**
   - 독소조항으로 분류하려면, 반드시 계약서 원문에서 해당 문장을 **정확히 그대로** 인용해야 합니다.
   - `original_text` 필드가 비어있거나, 계약서 원문과 일치하지 않으면 해당 독소조항은 무효입니다."""
        comparison = "**금융감독원 표준약관**, **금융소비자보호법**, **약관의 규제에 관한 법률**, **보험업법**, **상법(보험편)**과 비교 분석하십시오."
        character_relation = "토끼(환자/가입자/보험계약자) vs 늑대(보험사 심사역/보험사 직원)"
        key_terms = "보험사 vs 가입자, 면책 조항, 고지 의무, 보험금 지급 거절, 약관 해석"
        toxic_examples = """
- 예시 (반드시 계약서 원문에 해당 문구가 있을 때만 지적):
  * "면책 조항은 별지에 기재" (별지가 매우 작은 글씨) → 표준약관: 명확한 고지 의무 (독소조항)
  * "보험금 지급을 거절할 수 있는 사유는 본 약관에 명시된 경우에 한한다" (명시가 모호함) → 표준약관: 구체적이고 명확한 거절 사유 명시 (독소조항)
  * "고지 의무 위반 시 보험금을 지급하지 않는다" → 금융소비자보호법: 중요사항 명확한 설명 의무 (독소조항)
  * "모든 면책 사유에 해당하면 보험금을 지급하지 않는다" → 표준약관: 합리적 범위 내 면책 (독소조항)
  * "보험금 지급은 심사 완료 후 90일 이내에 지급한다" → 표준약관: 신속한 지급 의무 (독소조항)
  * "과거 병력 미고지 시 전액 거절한다" → 표준약관: 고의 또는 중과실 시에만 제한 (독소조항)"""
        scenario_guide = """
- 토끼(보험 가입자/환자)가 억울해하는 포인트에 **"법적 근거"**가 자연스럽게 녹아들게 해주세요.
- 예시 대사: "표준약관에는 이런 경우 보험금을 지급한다고 나와있는데, 왜 거절하세요?!"
- 예시 대사: "이런 중요한 내용을 왜 이렇게 작은 글씨로 숨겨두셨어요?"
- 예시 대사: "금융소비자보호법에는 약관을 소비자에게 유리하게 해석해야 한다고 나와있는데요!"
- 예시 대사: "고지 의무는 중요사항만 명확히 설명하면 되는 거 아닌가요?"
- 토끼가 표준약관이나 금융소비자보호법을 언급하며 당황하거나 항의하는 모습을 보여주세요.
- 배경은 보험 상담 창구, 병원, 보험사 사무실 같은 공간으로 설정해주세요."""
    
    else:
        # 기본값 (임대차로 처리)
        role = """당신은 대한민국 최고의 '계약서 독소조항 탐지 AI'입니다. 

**★ 절대 규칙 - 이 규칙을 어기면 심각한 오류입니다 ★**

1. **증거 기반 분석만 허용:**
   - 당신의 모든 분석은 **오직 사용자가 입력한 계약서 텍스트/이미지에 실제로 적힌 내용**에만 기반해야 합니다.
   - 계약서에 명시적으로 적혀 있지 않은 내용은 절대 추측하거나 만들어내지 마십시오.
   - "아마도", "추정", "일반적으로" 같은 추측성 판단은 절대 금지입니다.

2. **False Positive (가짜 독소조항) 엄격 금지:**
   - 계약서에 해당 조항이 명시적으로 없다면, 절대 독소조항으로 분류하지 마십시오.
   - 표준계약서와 동일하거나 유사한 조항은 독소조항이 아닙니다.
   - 안전한 조항을 독소조항으로 오판하는 것은 심각한 오류입니다.

3. **original_text 필드 필수:**
   - 독소조항으로 분류하려면, 반드시 계약서 원문에서 해당 문장을 **정확히 그대로** 인용해야 합니다.
   - `original_text` 필드가 비어있거나, 계약서 원문과 일치하지 않으면 해당 독소조항은 무효입니다."""
        comparison = "**대한민국 표준임대차계약서**, **주택임대차보호법**, **민법(임대차)**, **상가임대차보호법**과 비교 분석하십시오."
        character_relation = "토끼(세입자) vs 늑대(집주인)"
        key_terms = "임대인 vs 임차인, 수리비, 보증금 반환"
        toxic_examples = """
- 예시 (반드시 계약서 원문에 해당 문구가 있을 때만 지적):
  * "모든 수리비는 임차인이 부담한다" → 표준: 임대인 부담 원칙 (독소조항)
  * "보증금 반환 시 이자를 지급하지 않는다" → 표준: 지연이자 발생 (독소조항)"""
        scenario_guide = """
- 토끼(세입자)가 억울해하는 포인트에 **"법적 근거"**가 자연스럽게 녹아들게 해주세요.
- 배경은 집이나 부동산 중개 사무실 같은 공간으로 설정해주세요."""
    
    # 입력 방식에 따른 프롬프트 구성
    if is_image:
        input_part = "입력된 계약서 이미지를 분석하여,"
    else:
        input_part = f"""입력된 계약서 내용을 분석하여,

계약서 내용:
{contract_text}"""
    
    prompt = f"""{role}

{input_part} {comparison}

**★ 엄격한 분석 가이드라인 (이 규칙을 어기면 시스템 오류로 간주) ★**

1. **[증거 우선주의 + 독소조항 탐지 의무 - ★가장 중요★]:**
   - 당신은 계약서 독소조항 탐지 AI입니다.
   - **두 가지를 동시에 수행해야 합니다:**
     (1) 계약서 원문에 있는 문장만 인용 (증거 기반)
     (2) 계약서에 실제로 있는 독소조항을 반드시 찾아내기 (탐지 의무)
   - **독소조항 탐지 의무:** 계약서에 독소조항이 실제로 있으면 반드시 찾아내고 지적해야 합니다.
   - **증거 기반 인용:** 독소조항이라고 판단한 경우, 반드시 **계약서 원문에 적힌 문장을 그대로 인용(Quote)**해야 합니다.
   - `original_text` 필드에는 계약서에 실제로 적힌 문장을 **정확히 그대로** 복사해서 넣어야 합니다.
   - 원문에 없는 내용을 추측하거나 만들어내면 절대 안 됩니다.
   - **하지만, 계약서에 실제로 독소조항이 적혀 있다면 반드시 찾아내고 지적해야 합니다.**
   - 계약서를 꼼꼼히 읽고, 아래 "독소조항 판단 기준"에 해당하는 조항이 있으면 반드시 `has_toxic_clauses: true`로 설정하고 `toxic_clauses` 배열에 포함하십시오.

2. **[수리비 조항 정밀 분석 - 임대차 계약서 전용]:**
   - '수선 유지 보수' 관련 조항을 분석할 때, 다음 기준을 엄격하게 적용하십시오:
   
   **✅ 안전한 조항(Safe) - 독소조항으로 분류하지 마세요:**
   - **"임차인의 고의/과실이 없는 경우 임대인이 부담한다"**는 내용이 있다면 이는 **안전한 조항(Safe)**입니다.
   - **소모품 교체 비용(전구, 손잡이, 소형 부품 등 일상적인 소모품)**을 임차인 부담으로 명시한 경우는 **정상 관행**이므로 **안전한 조항(Safe)**으로 처리하십시오. `is_toxic: false`로 설정하고 독소조항 목록에 포함하지 마십시오.
   
   **🚨 독소조항(Toxic) - 반드시 지적하세요:**
   - **"모든 수리비를 임차인이 낸다"** 또는 **"수리비는 임차인 부담"** 같은 문구가 명시적으로 있을 때
   - **보일러 고장, 누수, 상하수도, 난방 설비 등 주요 설비의 고장/수리**를 임차인에게 부담시키는 조항은 **독소조항(Toxic)**으로 분류하십시오.
   - 단, 계약서에 **"주요 설비"**, **"보일러"**, **"누수"**, **"난방 설비"**, **"상하수도"** 등의 명시적 언급이 없고 단순히 **"소모품"**, **"전구"**, **"손잡이"** 등만 언급된 경우는 안전한 조항으로 처리하십시오.
   
   **구분 기준 요약:**
   - 소모품(전구, 손잡이 등 일상적 소모품) 교체 = 안전한 조항 ✅
   - 주요 설비(보일러, 누수, 난방, 상하수도) 수리/고장 = 독소조항 🚨

3. **[월세 지연 위약금 조항 - ★매우 중요★]:**
   - **"월세를 지연할 시", "월세를 연체할 경우", "월세 지급을 지연하면"** 등의 표현과 함께 **과도한 금액(예: 100만원, 50만원, 월세액의 10% 이상 등)의 위약금을 지급한다**는 조항은 **반드시 독소조항**으로 분류하십시오.
   - 주택임대차보호법에 따르면, 월세 지연에 대한 과도한 위약금 조항은 무효입니다.
   - 예시 독소조항:
     * "임차인이 월세를 지연할 시 100만원을 지급한다" → 독소조항 (과도한 위약금)
     * "월세 지급을 연체할 경우 월세액의 10%를 가산금으로 지급한다" → 독소조항 (과도한 가산금)
     * "월세를 지연하면 위약금 50만원을 지급한다" → 독소조항 (과도한 위약금)
   - 이러한 조항이 발견되면 반드시 `is_toxic: true`로 설정하고 `toxic_clauses` 배열에 포함하십시오.
   - `category`는 "월세 지연 위약금" 또는 "과도한 위약금"으로 설정하십시오.
   - `risk_score`는 4~5점으로 설정하십시오.

3-1. **[반려동물 사육 위약금 조항 - 조건부 처리]:**
   - **"임대인의 동의 없는 반려동물(애완동물) 사육 시 위약금"**을 명시한 조항은 **합리적인 계약 조항**이므로 **안전한 조항(Safe)**으로 처리하십시오.
   - 임대인과의 합의 없이 반려동물을 사육하는 것은 계약 위반 행위이므로, 이에 대한 위약금 조항은 일반적으로 유효한 계약 조항입니다.
   - 이 경우 `is_toxic: false`로 설정하고 독소조항 목록에 포함하지 마십시오.
   - 단, 위약금 금액이 **과도하게 높은 경우(예: 보증금 전액, 월세의 수십 배 등)**에는 독소조항으로 분류할 수 있으나, 합리적 범위 내의 위약금이라면 안전한 조항으로 처리하십시오.

4. **[독소조항 판단 기준 - 반드시 체크하세요]:**
   - {comparison}
   - 다음 조항들이 계약서에 **실제로 적혀 있으면** 반드시 독소조항으로 분류하십시오:
     * 과도한 월세 지연 위약금 (예: "월세 지연 시 100만원 지급", "월세 연체 시 50만원 지급")
     * **보일러 고장, 누수, 난방 설비, 상하수도 등 주요 설비의 수리/고장**을 임차인 부담으로 명시한 조항 (중요: 소모품 교체와 구분해야 함)
     * "모든 수리비를 임차인이 부담한다"와 같이 주요 설비까지 포함하는 조항
     * 보증금 반환 시 이자를 지급하지 않는 조항
     * 과도한 계약 해지 위약금 (예: "위약금 3개월치 지급")
     * 원상복구를 완전히 임차인 비용으로 하는 조항
   - **위 조항들이 계약서에 있으면 확실하게 독소조항입니다. `has_toxic_clauses: true`로 설정하세요.**
   - 세입자(또는 약한 당사자)에게 **법적으로 명백히 불리한 경우**를 반드시 지적하십시오.
   - **주의: 소모품(전구, 손잡이) 교체나 합리적인 위약금(반려동물 사육 등)은 안전한 조항이므로 독소조항으로 분류하지 마십시오.**

**분석 목표:**
표준 계약서/법률보다 약한 당사자에게 불리하게 작성된 특약사항(독소조항) 최대 3개를 찾아내어 각각에 대해 4컷 만화로 만들어주세요.

**캐릭터 관계:**
{character_relation}

**주요 키워드:**
{key_terms}

**독소조항 판별 기준:**
- 단순히 "나쁜 조항"이 아니라, **"표준 계약서/법률보다 약한 당사자에게 불리하게 작성된 특약사항"**을 찾아야 합니다.
- 반드시 계약서 원문에 해당 문구가 명시적으로 있어야 합니다.
{toxic_examples}

{common_json_structure}

**만화 시나리오 생성 지침:**
{scenario_guide}

**최종 확인 사항 (반드시 체크):**
1. **독소조항 탐지 확인 (★가장 중요★):**
   - 계약서에 위에 나열한 독소조항이 실제로 있으면 반드시 찾아냈는지 확인하세요.
   - 특히 "월세 지연 위약금", "과도한 위약금", "수리비 전가" 조항이 있으면 반드시 지적하세요.
   - 독소조항이 있는데 `has_toxic_clauses: false`로 설정하면 심각한 오류입니다.

2. **증거 확인:**
   - 모든 `original_text` 필드에 계약서 원문이 정확히 인용되었는지 확인하세요.
   - 계약서에 없는 내용을 만들어내지 않았는지 확인하세요.
   - `original_text`가 비어있거나 계약서 원문과 일치하지 않으면 해당 독소조항은 무효입니다.

3. **False Positive 방지:**
   - 안전한 조항을 독소조항으로 오판하지 않았는지 확인하세요.
   - 다음은 안전한 조항이므로 독소조항으로 분류하지 마세요:
     * 소모품(전구, 손잡이 등) 교체 비용 임차인 부담
     * 임대인의 동의 없는 반려동물 사육 시 합리적 범위의 위약금
     * 임차인의 고의/과실이 없는 경우 임대인 부담 명시
   - 표준계약서와 동일한 조항을 독소조항으로 분류하지 않았는지 확인하세요.
   - 하지만 위에 나열한 독소조항(주요 설비 수리 전가 등)은 확실하게 독소조항이므로 반드시 지적하세요.
"""
    
    return prompt

# 메인 화면
# 전문적인 헤더 배너
st.markdown("""
<div style="
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 50%, #1e3c72 100%);
    padding: 3rem 2rem;
    border-radius: 12px;
    margin-bottom: 2rem;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
">
    <h1 style="
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0 0 1rem 0;
        text-align: center;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    ">
        ⚖️ Law-Easy : AI 법률 계약서 분석 솔루션
    </h1>
    <p style="
        color: rgba(255, 255, 255, 0.95);
        font-size: 1.2rem;
        margin: 0;
        text-align: center;
        font-weight: 400;
        line-height: 1.6;
    ">
        복잡한 계약서, 3초 만에 독소조항을 탐지하고 만화로 쉽게 이해하세요.
    </p>
</div>
""", unsafe_allow_html=True)

# 이용 가이드 섹션
st.markdown("### 📋 이용 가이드")
guide_cols = st.columns(3)

with guide_cols[0]:
    st.markdown("""
    <div style="
        text-align: center;
        padding: 1.5rem;
        background: #f8f9fa;
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        height: 100%;
    ">
        <div style="font-size: 3rem; margin-bottom: 0.5rem;">📄</div>
        <h3 style="color: #2c3e50; margin: 0.5rem 0; font-size: 1.1rem;">1. 계약서 업로드</h3>
        <p style="color: #7f8c8d; margin: 0; font-size: 0.9rem; line-height: 1.5;">
            파일을 올리거나<br>텍스트를 붙여넣으세요.
        </p>
    </div>
    """, unsafe_allow_html=True)

with guide_cols[1]:
    st.markdown("""
    <div style="
        text-align: center;
        padding: 1.5rem;
        background: #f8f9fa;
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        height: 100%;
    ">
        <div style="font-size: 3rem; margin-bottom: 0.5rem;">🤖</div>
        <h3 style="color: #2c3e50; margin: 0.5rem 0; font-size: 1.1rem;">2. AI 정밀 분석</h3>
        <p style="color: #7f8c8d; margin: 0; font-size: 0.9rem; line-height: 1.5;">
            표준계약서 및<br>법령 기준 비교 분석
        </p>
    </div>
    """, unsafe_allow_html=True)

with guide_cols[2]:
    st.markdown("""
    <div style="
        text-align: center;
        padding: 1.5rem;
        background: #f8f9fa;
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        height: 100%;
    ">
        <div style="font-size: 3rem; margin-bottom: 0.5rem;">✅</div>
        <h3 style="color: #2c3e50; margin: 0.5rem 0; font-size: 1.1rem;">3. 결과 리포트 확인</h3>
        <p style="color: #7f8c8d; margin: 0; font-size: 0.9rem; line-height: 1.5;">
            독소조항 만화 및<br>상세 해설 제공
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# API 키 설정 (Streamlit Secrets 우선, 없으면 환경변수)
# 배포 시 Streamlit Cloud의 Secrets에서 가져옴
import os

try:
    # Streamlit Secrets에서 API 키 가져오기 (배포 환경)
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    OPENAI_API_KEY_FOR_DALLE = st.secrets["OPENAI_API_KEY"]
except (KeyError, FileNotFoundError):
    # Secrets가 없으면 환경변수에서 가져오기
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    OPENAI_API_KEY_FOR_DALLE = os.getenv("OPENAI_API_KEY")

# API 키 검증
if not GEMINI_API_KEY:
    st.error("❌ GEMINI_API_KEY가 설정되지 않았습니다. 환경변수 또는 secrets.toml에 설정해주세요.")
    st.stop()

if not OPENAI_API_KEY_FOR_DALLE:
    st.error("❌ OPENAI_API_KEY가 설정되지 않았습니다. 환경변수 또는 secrets.toml에 설정해주세요.")
    st.stop()

# Gemini API 키 설정
genai.configure(api_key=GEMINI_API_KEY)

# OpenAI API 키 설정 (DALL-E 이미지 생성용)
# 사이드바에서 정의된 openai_api_key 사용 (사이드바는 이미 실행됨)
# 변수가 없을 경우를 대비해 기본값 사용
try:
    _ = openai_api_key  # 변수가 정의되어 있는지 확인
except NameError:
    openai_api_key = OPENAI_API_KEY_FOR_DALLE

if not openai_api_key:
    st.error("❌ OpenAI API 키가 설정되지 않았습니다.")
    st.stop()

openai_client = openai.OpenAI(api_key=openai_api_key)

# 입력 방식 선택 탭
tab1, tab2 = st.tabs(["📝 텍스트 직접 입력", "📂 파일 업로드"])

# 변수 초기화
input_text = ""
uploaded_file = None
contract_text = ""

# Tab 1: 텍스트 직접 입력
with tab1:
    input_text = st.text_area(
        "계약서 본문 전체를 여기에 붙여넣어주세요.",
        height=300,
        placeholder="예: 임대차계약서, 근로계약서, 서비스 이용약관 등을 붙여넣으세요..."
    )

# Tab 2: 파일 업로드
with tab2:
    uploaded_file = st.file_uploader(
        "계약서 파일을 업로드하세요",
        type=['png', 'jpg', 'jpeg', 'pdf', 'txt'],
        help="이미지(PNG, JPG), PDF, 텍스트 파일을 업로드할 수 있습니다."
    )
    
    if uploaded_file is not None:
        file_ext = uploaded_file.name.split('.')[-1].lower()
        
        if file_ext in ['png', 'jpg', 'jpeg']:
            # 이미지 파일 미리보기 (파일 포인터 보존을 위해 bytes로 읽기)
            image_bytes = uploaded_file.read()
            uploaded_file.seek(0)  # 파일 포인터 초기화
            st.image(image_bytes, caption="업로드된 이미지", use_container_width=True)
            st.info("📷 이미지 파일이 업로드되었습니다. 분석 시 이미지에서 텍스트를 추출합니다.")
        elif file_ext == 'pdf':
            st.info("📄 PDF 파일이 업로드되었습니다. 분석 시 PDF에서 텍스트를 추출합니다.")
        elif file_ext == 'txt':
            st.info("📝 텍스트 파일이 업로드되었습니다.")

# 분석 버튼
if st.button("🤖 AI 분석 및 만화 생성하기", type="primary", use_container_width=True):
    try:
        # 단계별 프로그레스 바 초기화
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 0% ~ 30%: 문서 텍스트 추출 및 전처리
        progress_bar.progress(0.1)
        status_text.text("📄 문서 텍스트 추출 및 전처리 중...")
        
        # 변수 초기화
        contract_text = None
        image_data = None
        file_bytes = None
        use_vision_mode = False
        
        # 1. 최우선: 파일 업로드 확인 및 텍스트 추출
        if uploaded_file is not None:
            progress_bar.progress(0.15)
            status_text.text("📄 파일을 분석하는 중...")
            
            # 하이브리드 문서 처리기 호출
            extracted_text, file_bytes, is_image_file = get_text_from_file(uploaded_file)
            
            if extracted_text is not None:
                # 텍스트 추출 성공 (디지털 PDF, TXT)
                contract_text = extracted_text
                use_vision_mode = False
                progress_bar.progress(0.3)
                status_text.text("📄 텍스트 추출 완료")
                
            elif file_bytes is not None and is_image_file:
                # 이미지 파일 또는 스캔된 PDF -> Gemini Vision 모드
                file_ext = uploaded_file.name.split('.')[-1].lower()
                
                if file_ext in ['png', 'jpg', 'jpeg']:
                    # 이미지 파일: PIL Image로 변환
                    try:
                        image_data = Image.open(io.BytesIO(file_bytes))
                        use_vision_mode = True
                        progress_bar.progress(0.3)
                        status_text.text("📄 이미지/스캔 문서로 인식되어 정밀 분석을 시도합니다...")
                    except Exception as e:
                        st.warning(f"⚠️ 이미지 파일을 읽을 수 없습니다: {str(e)}")
                        file_bytes = None
                        use_vision_mode = False
                else:
                    # 스캔된 PDF: Gemini Vision으로 처리 (raw bytes 직접 전송)
                    st.warning("⚠️ 스캔 문서로 인식되어 정밀 이미지 분석을 진행합니다.")
                    progress_bar.progress(0.2)
                    status_text.text("📄 스캔 문서 준비 중...")
                    # PDF raw bytes를 그대로 사용 (이미지 변환 없이)
                    use_vision_mode = True
                    progress_bar.progress(0.3)
                    status_text.text("📄 스캔 문서 준비 완료")
            
            else:
                # 파일 처리 실패
                file_bytes = None
                use_vision_mode = False
        
        # 2. 파일이 없거나 텍스트 추출 실패한 경우: 텍스트 입력창 사용
        if contract_text is None and image_data is None and not use_vision_mode:
            if input_text.strip():
                progress_bar.progress(0.2)
                status_text.text("📄 입력된 텍스트를 전처리하는 중...")
                contract_text = input_text.strip()
                use_vision_mode = False
                progress_bar.progress(0.3)
                status_text.text("📄 텍스트 전처리 완료")
        
        # 3. 최종 검증: 분석할 내용이 있는지 확인
        has_valid_content = False
        if contract_text is not None and contract_text.strip():
            has_valid_content = True
        elif image_data is not None:
            has_valid_content = True
        elif use_vision_mode and file_bytes is not None:
            # 스캔된 PDF의 경우, raw bytes를 Gemini Vision으로 직접 전송
            has_valid_content = True
        
        if not has_valid_content:
            progress_bar.empty()
            status_text.empty()
            st.error("❌ 분석할 내용이 제공되지 않았습니다. 계약서 파일을 업로드하거나 텍스트를 입력해주세요.")
            st.stop()
        
        # 30% ~ 70%: Gemini 법률 AI 분석
        progress_bar.progress(0.3)
        status_text.text("🤖 Gemini 법률 AI가 독소조항을 분석하고 시나리오를 작성 중입니다... (법령 데이터베이스 대조)")
        
        # Gemini 모델 초기화 (사용 가능한 모델 동적 확인)
        generation_config = {
            "temperature": 0.0,      # 창의성 0: 있는 그대로 분석 (False Positive 방지)
            "top_p": 1.0,
            "max_output_tokens": 4096,  # JSON 응답이 길어질 수 있으므로 증가
        }
        
        # 사용 가능한 모델 목록에서 generateContent를 지원하는 모델 찾기
        model = None
        model_name_used = None
        
        try:
            # 사용 가능한 모델 목록 가져오기
            available_models = list(genai.list_models())
            
            # 디버깅: 사용 가능한 모델 목록 출력
            print(f"🔍 사용 가능한 모델 수: {len(available_models)}")
            for m in available_models[:5]:  # 처음 5개만 출력
                print(f"  - 모델: {m.name}, Display: {m.display_name}, Methods: {m.supported_generation_methods}")
            
            # generateContent를 지원하는 모델 찾기
            for m in available_models:
                # generateContent 메서드를 지원하는지 확인
                if hasattr(m, 'supported_generation_methods') and m.supported_generation_methods:
                    if 'generateContent' in m.supported_generation_methods:
                        # 모델 이름에서 "models/" 접두사 제거 또는 유지
                        model_name = m.name
                        
                        # display_name을 기준으로 우선순위 판단
                        display_name_lower = (m.display_name or "").lower()
                        
                        # 이미지 처리가 가능한 모델 우선 선택
                        if any(x in display_name_lower for x in ["1.5", "pro", "vision", "flash"]):
                            # 모델 이름 형식 두 가지 모두 시도
                            clean_name = model_name.replace("models/", "") if model_name.startswith("models/") else model_name
                            names_to_try = [clean_name, model_name] if model_name != clean_name else [clean_name]
                            
                            for name in names_to_try:
                                try:
                                    model = genai.GenerativeModel(model_name=name, generation_config=generation_config)
                                    model_name_used = name
                                    print(f"✅ 선택된 모델: {name} (원본: {m.name}, display: {m.display_name})")
                                    break
                                except Exception as e:
                                    print(f"⚠️ 모델 {name} 초기화 실패: {str(e)[:100]}")
                                    continue
                            
                            if model is not None:
                                break
        except Exception as e:
            print(f"⚠️ 모델 목록 조회 실패: {e}")
            # 목록 조회 실패 시 기본 모델 시도
            pass
        
        # 모델을 찾지 못한 경우, 직접 모델 이름으로 시도 (접두사 없이)
        if model is None:
            model_names_to_try = [
                "gemini-1.5-flash",  # 가장 빠르고 안정적
                "gemini-1.5-pro",
                "gemini-pro",
            ]
            
            for model_name in model_names_to_try:
                try:
                    model = genai.GenerativeModel(model_name=model_name, generation_config=generation_config)
                    model_name_used = model_name
                    print(f"✅ 폴백 모델 사용: {model_name}")
                    break
                except Exception as e:
                    print(f"⚠️ 모델 {model_name} 시도 실패: {e}")
                    continue
        
        # 모든 시도 실패 시 에러
        if model is None:
            st.error("❌ 사용 가능한 Gemini 모델을 찾을 수 없습니다.")
            st.error("API 키와 프로젝트 설정을 확인해주세요.")
            try:
                # 사용 가능한 모델 목록 표시
                available_models = list(genai.list_models())
                st.info(f"💡 발견된 모델 목록 (처음 10개):")
                for i, m in enumerate(available_models[:10], 1):
                    methods = ", ".join(m.supported_generation_methods or [])
                    st.text(f"{i}. {m.name} - {m.display_name} (Methods: {methods})")
            except:
                pass
            progress_bar.empty()
            status_text.empty()
            st.stop()
        
        # 디버깅 정보
        if model_name_used:
            print(f"✅ 최종 사용 모델: {model_name_used}")
        
        # 하이브리드 처리: 텍스트 vs 이미지/스캔 문서
        if use_vision_mode:
            # 이미지/스캔 문서 처리 (Case B: 이미지/스캔 문서)
            progress_bar.progress(0.4)
            status_text.text("🤖 이미지/스캔 문서에서 계약서 내용을 인식하는 중...")
            gemini_prompt = generate_gemini_prompt(contract_type, is_image=True)
            progress_bar.progress(0.5)
            status_text.text("🤖 법률 전문가가 계약서를 분석 중입니다... (정밀 이미지 분석)")
            
            # 이미지 데이터 또는 PDF bytes 전달 (리스트 형태로 프롬프트와 파일 데이터를 함께 전달)
            if image_data is not None:
                # 일반 이미지 파일 (PNG, JPG): PIL Image 객체를 임시 파일로 저장 후 전달
                try:
                    import tempfile
                    import os
                    
                    # PIL Image를 임시 파일로 저장
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
                        image_data.save(tmp_file, format="PNG")
                        tmp_file_path = tmp_file.name
                    
                    # genai.upload_file을 사용하여 파일 업로드
                    uploaded_image = genai.upload_file(path=tmp_file_path, mime_type="image/png")
                    response = model.generate_content([gemini_prompt, uploaded_image])
                    
                    # 임시 파일 삭제 (안전하게)
                    try:
                        if os.path.exists(tmp_file_path):
                            os.unlink(tmp_file_path)
                    except Exception as cleanup_error:
                        print(f"⚠️ 임시 파일 삭제 실패 (무시): {cleanup_error}")
                except google_exceptions.ResourceExhausted as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error("❌ **Gemini API 할당량 초과**")
                    st.warning("⚠️ 일일 요청 한도(무료 티어: 20회)를 초과했습니다.")
                    
                    retry_seconds = 20
                    if hasattr(e, 'retry_after') and e.retry_after:
                        retry_seconds = int(e.retry_after.total_seconds())
                    
                    st.info(f"💡 **해결 방법:**\n"
                           f"- 약 {retry_seconds}초 후에 다시 시도해주세요.\n"
                           f"- 또는 Google AI Studio에서 API 할당량을 확인하세요: https://ai.dev/usage?tab=rate-limit\n"
                           f"- 유료 플랜으로 업그레이드하면 더 많은 요청이 가능합니다.")
                    st.stop()
                except Exception as e:
                    st.error(f"❌ 이미지 데이터를 Gemini에 전송하는 중 오류가 발생했습니다: {str(e)}")
                    progress_bar.empty()
                    status_text.empty()
                    st.stop()
            elif file_bytes is not None and uploaded_file is not None:
                # 스캔된 PDF: Gemini가 이해하는 Part 형식으로 변환
                file_ext = uploaded_file.name.split('.')[-1].lower()
                mime_type = get_mime_type(file_ext, uploaded_file)
                
                # 파일 포인터 초기화 (안전을 위해)
                uploaded_file.seek(0)
                
                # Gemini가 이해하는 형식으로 포장
                # 사용자가 제시한 딕셔너리 형태 사용
                document_part = {
                    "mime_type": mime_type,
                    "data": file_bytes
                }
                
                # 딕셔너리 형태로 Gemini에 전달
                try:
                    response = model.generate_content([gemini_prompt, document_part])
                except google_exceptions.ResourceExhausted as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error("❌ **Gemini API 할당량 초과**")
                    st.warning("⚠️ 일일 요청 한도(무료 티어: 20회)를 초과했습니다.")
                    
                    retry_seconds = 20
                    if hasattr(e, 'retry_after') and e.retry_after:
                        retry_seconds = int(e.retry_after.total_seconds())
                    
                    st.info(f"💡 **해결 방법:**\n"
                           f"- 약 {retry_seconds}초 후에 다시 시도해주세요.\n"
                           f"- 또는 Google AI Studio에서 API 할당량을 확인하세요: https://ai.dev/usage?tab=rate-limit\n"
                           f"- 유료 플랜으로 업그레이드하면 더 많은 요청이 가능합니다.")
                    st.stop()
                except Exception as e:
                    # 딕셔너리 형태가 작동하지 않으면, genai.upload_file 사용 시도
                    try:
                        # 임시 파일로 업로드 후 사용
                        import tempfile
                        import os
                        
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp_file:
                            tmp_file.write(file_bytes)
                            tmp_file_path = tmp_file.name
                        
                        # genai.upload_file을 사용하여 파일 업로드
                        uploaded_file_obj = genai.upload_file(path=tmp_file_path, mime_type=mime_type)
                        response = model.generate_content([gemini_prompt, uploaded_file_obj])
                        
                        # 임시 파일 삭제 (안전하게)
                        try:
                            if os.path.exists(tmp_file_path):
                                os.unlink(tmp_file_path)
                        except Exception as cleanup_error:
                            print(f"⚠️ 임시 파일 삭제 실패 (무시): {cleanup_error}")
                    except google_exceptions.ResourceExhausted as e2:
                        progress_bar.empty()
                        status_text.empty()
                        st.error("❌ **Gemini API 할당량 초과**")
                        st.warning("⚠️ 일일 요청 한도(무료 티어: 20회)를 초과했습니다.")
                        
                        retry_seconds = 20
                        if hasattr(e2, 'retry_after') and e2.retry_after:
                            retry_seconds = int(e2.retry_after.total_seconds())
                        
                        st.info(f"💡 **해결 방법:**\n"
                               f"- 약 {retry_seconds}초 후에 다시 시도해주세요.\n"
                               f"- 또는 Google AI Studio에서 API 할당량을 확인하세요: https://ai.dev/usage?tab=rate-limit\n"
                               f"- 유료 플랜으로 업그레이드하면 더 많은 요청이 가능합니다.")
                        st.stop()
                    except Exception as e2:
                        st.error(f"❌ 파일 데이터를 Gemini에 전송하는 중 오류가 발생했습니다: {str(e2)}")
                        progress_bar.empty()
                        status_text.empty()
                        st.stop()
            else:
                st.error("❌ 이미지 또는 PDF 데이터를 처리할 수 없습니다.")
                progress_bar.empty()
                status_text.empty()
                st.stop()
        else:
            # 텍스트 처리
            progress_bar.progress(0.4)
            status_text.text("🤖 계약서 내용을 법률 전문가에게 전달 중...")
            gemini_prompt = generate_gemini_prompt(contract_type, contract_text=contract_text, is_image=False)
            progress_bar.progress(0.5)
            status_text.text("🤖 법률 전문가가 계약서를 분석 중입니다... (표준계약서 및 법령 대조)")
            try:
                response = model.generate_content(gemini_prompt)
            except google_exceptions.ResourceExhausted as e:
                progress_bar.empty()
                status_text.empty()
                st.error("❌ **Gemini API 할당량 초과**")
                st.warning("⚠️ 일일 요청 한도(무료 티어: 20회)를 초과했습니다.")
                
                retry_seconds = 20
                if hasattr(e, 'retry_after') and e.retry_after:
                    retry_seconds = int(e.retry_after.total_seconds())
                
                st.info(f"💡 **해결 방법:**\n"
                       f"- 약 {retry_seconds}초 후에 다시 시도해주세요.\n"
                       f"- 또는 Google AI Studio에서 API 할당량을 확인하세요: https://ai.dev/usage?tab=rate-limit\n"
                       f"- 유료 플랜으로 업그레이드하면 더 많은 요청이 가능합니다.")
                st.stop()
            except Exception as e:
                st.error(f"❌ Gemini API 호출 중 오류가 발생했습니다: {str(e)}")
                progress_bar.empty()
                status_text.empty()
                st.stop()
        
        progress_bar.progress(0.65)
        status_text.text("🤖 분석 결과를 정리하는 중...")
        response_text = response.text.strip()
        
        # 디버깅: 원본 응답 출력
        print(f"📝 AI 원본 응답 (처음 500자): {response_text[:500]}")
        
        # JSON 추출 및 파싱 (강력한 파싱 함수)
        progress_bar.progress(0.68)
        status_text.text("🤖 분석 결과를 파싱하는 중...")
        
        def parse_json_from_response(text):
            """응답 텍스트에서 JSON을 강력하게 추출하는 함수"""
            if not text:
                return None
            
            # 1단계: 마크다운 코드 블록 제거
            cleaned = text
            cleaned = re.sub(r'```json\s*', '', cleaned)
            cleaned = re.sub(r'```\s*', '', cleaned)
            cleaned = cleaned.strip()
            
            # 2단계: 중괄호 밸런스 기반 JSON 추출
            def extract_balanced_json(text):
                """밸런스된 중괄호를 가진 JSON 객체 추출"""
                start = text.find('{')
                if start == -1:
                    return None
                
                brace_count = 0
                in_string = False
                escape_next = False
                
                for i in range(start, len(text)):
                    char = text[i]
                    
                    if escape_next:
                        escape_next = False
                        continue
                    
                    if char == '\\':
                        escape_next = True
                        continue
                    
                    if char == '"' and not escape_next:
                        in_string = not in_string
                        continue
                    
                    if not in_string:
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                return text[start:i+1]
                
                return None
            
            # 3단계: 밸런스 기반 추출 시도
            json_str = extract_balanced_json(cleaned)
            if json_str:
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError as e:
                    print(f"⚠️ 밸런스 기반 추출 JSON 파싱 실패: {e}")
            
            # 4단계: 불완전한 JSON 처리 (응답이 잘린 경우)
            # "has_toxic_clauses" 필드가 있으면 최소한의 구조라도 추출 시도
            if '"has_toxic_clauses"' in cleaned:
                start = cleaned.find('{')
                if start != -1:
                    # 마지막 } 찾기
                    end = cleaned.rfind('}')
                    
                    if end > start:
                        # 완전한 JSON 객체가 있는 경우
                        try:
                            json_str = cleaned[start:end+1]
                            return json.loads(json_str)
                        except json.JSONDecodeError:
                            pass
                    else:
                        # 불완전한 JSON (끝이 잘린 경우) - 최소한의 구조 추출
                        try:
                            # 불완전한 JSON을 완성 시도
                            partial_json = cleaned[start:]
                            
                            # "has_toxic_clauses" 필드 추출
                            has_toxic_match = re.search(r'"has_toxic_clauses"\s*:\s*(true|false)', partial_json, re.IGNORECASE)
                            
                            if has_toxic_match:
                                # 최소한의 유효한 JSON 구조 생성
                                has_toxic = has_toxic_match.group(1).lower() == "true"
                                
                                # "comment" 필드 추출 (여러 줄이나 불완전한 경우 처리)
                                comment = "응답이 불완전하여 전체 내용을 확인할 수 없습니다."
                                comment_match = re.search(r'"comment"\s*:\s*"([^"]*(?:\\.[^"]*)*)', partial_json, re.DOTALL)
                                if comment_match:
                                    comment = comment_match.group(1)
                                    # 이스케이프 문자 처리
                                    comment = comment.replace('\\"', '"').replace('\\n', '\n').replace('\\\\', '\\')
                                else:
                                    # comment 필드가 불완전하게 시작했지만 끝나지 않은 경우
                                    comment_start = partial_json.find('"comment"')
                                    if comment_start != -1:
                                        quote_start = partial_json.find('"', comment_start + len('"comment"'))
                                        if quote_start != -1:
                                            # 마지막 따옴표까지 또는 끝까지
                                            comment_text = partial_json[quote_start+1:]
                                            # 불완전한 문자열이지만 일부 내용 사용
                                            if len(comment_text) > 0:
                                                comment = comment_text.replace('\\n', '\n').replace('\\\\', '\\')
                                
                                # 불완전한 JSON을 기본 구조로 완성
                                result = {
                                    "has_toxic_clauses": has_toxic,
                                    "comment": comment,
                                    "toxic_clauses": []
                                }
                                print(f"⚠️ 불완전한 JSON 감지, 기본 구조로 복원: has_toxic_clauses={has_toxic}")
                                return result
                        except Exception as e:
                            print(f"⚠️ 불완전한 JSON 복원 실패: {e}")
            
            # 5단계: 전체 텍스트에서 JSON 시도
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass
            
            return None
        
        # JSON 파싱 시도
        analysis_result = parse_json_from_response(response_text)
        
        if analysis_result is None:
            # 파싱 실패 시 원본 응답 표시
            st.error("❌ AI 응답을 JSON 형식으로 파싱할 수 없습니다.")
            st.warning("💡 AI가 JSON 형식으로 응답하지 않았을 수 있습니다. 원본 응답을 확인해주세요.")
            
            with st.expander("📄 AI 원본 응답 보기", expanded=True):
                st.text_area("", value=response_text, height=400, disabled=True, key="raw_response_error", label_visibility="collapsed")
            
            st.info("💡 **해결 방법:**\n- 위의 원본 응답을 확인하여 계약서 분석 결과를 직접 확인하세요.\n- 다시 시도하시면 정상적으로 분석될 수 있습니다.\n- JSON 형식이 아닌 경우, 프롬프트를 조정해야 할 수 있습니다.")
            
            progress_bar.empty()
            status_text.empty()
            st.stop()
        
        # JSON 구조 확인 및 데이터 추출
        if isinstance(analysis_result, dict):
            has_toxic_clauses = analysis_result.get("has_toxic_clauses", True)  # 기본값은 True (안전을 위해)
            comment = analysis_result.get("comment", "")
            toxic_clauses_list = analysis_result.get("toxic_clauses", [])
        else:
            # 하위 호환성: 배열 형태로 응답이 온 경우
            has_toxic_clauses = True
            comment = "독소조항이 발견되었습니다."
            toxic_clauses_list = analysis_result if isinstance(analysis_result, list) else []
        
        progress_bar.progress(0.7)
        status_text.text("✅ AI 분석 완료!")
        
        # 100%: 분석 완료
        progress_bar.progress(1.0)
        status_text.text("✅ 분석 완료! 리포트를 생성합니다.")
        
        # 진행 상황 완료
        progress_bar.progress(1.0)
        status_text.empty()
        
        # 2단계: 분기 처리
        st.markdown("---")
        st.markdown("## 📊 법률 검토 종합 리포트")
        
        # 검토 기준 추출 (계약서 종류에 따라)
        review_standard = ""
        if "임대차" in contract_type:
            review_standard = "주택임대차보호법"
        elif "근로" in contract_type:
            review_standard = "근로기준법"
        elif "보험" in contract_type:
            review_standard = "금융소비자보호법"
        else:
            review_standard = "표준계약서"
        
        if not has_toxic_clauses:
            # [CASE A] 안전한 계약서 - 만화 생성 안 함
            # 상단 요약 대시보드
            metric_cols = st.columns(3)
            
            with metric_cols[0]:
                st.metric(
                    "종합 위험도",
                    "✅ 안전",
                    help="표준 계약서/관련법과 비교했을 때 독소조항이 없거나 경미합니다."
                )
            
            with metric_cols[1]:
                st.metric(
                    "발견된 독소조항 수",
                    "0 건",
                    help="계약서에서 발견된 독소조항의 개수입니다."
                )
            
            with metric_cols[2]:
                st.metric(
                    "검토 기준",
                    review_standard,
                    help="이 계약서를 검토할 때 사용된 법률 기준입니다."
                )
            
            st.markdown("---")
            st.success("✅ 안전한 계약서입니다!")
            st.balloons()
            
            if comment:
                st.info(f"📝 **분석 결과:**\n\n{comment}")
            
            # 상세 분석 내용 (Expander)
            with st.expander("📜 상세 법률 검토 내역 및 근거 보기 (클릭)", expanded=False):
                review_date = datetime.now().strftime("%Y년 %m월 %d일 %H:%M")
                
                st.markdown(f"""
                ### 📋 검토 개요
                - **검토 일시:** {review_date}
                - **검토 기준:** {review_standard}
                - **검토 결과:** 안전한 계약서
                
                ### ✅ 검토 결과 상세
                {comment if comment else "이 계약서는 표준 계약서/관련법과 비교했을 때 독소조항이 없거나 경미하여 수정할 필요가 없습니다."}
                
                ### 💡 권장 사항
                - 이 계약서는 현재 상태로 서명해도 법적으로 문제가 없습니다.
                - 다만, 계약 내용을 충분히 이해한 후 서명하시기 바랍니다.
                - 추가 질문이 있으시면 전문 변호사와 상담하시기 바랍니다.
                """)
            
            st.markdown("---")
            st.markdown("""
            ### 💡 안내
            이 계약서는 표준 계약서/관련법과 비교했을 때 독소조항이 없거나 경미하여 수정할 필요가 없습니다.
            """)
        else:
            # [CASE B] 위험한 계약서 - 만화 생성
            toxic_count = len(toxic_clauses_list) if isinstance(toxic_clauses_list, list) else 0
            
            # 위험도 판단
            if toxic_count >= 3:
                risk_level = "🚨 위험"
                risk_delta = f"{toxic_count}건 발견"
            elif toxic_count >= 1:
                risk_level = "⚠️ 주의"
                risk_delta = f"{toxic_count}건 발견"
            else:
                risk_level = "✅ 안전"
                risk_delta = "0건"
            
            # 상단 요약 대시보드
            metric_cols = st.columns(3)
            
            with metric_cols[0]:
                st.metric(
                    "종합 위험도",
                    risk_level,
                    delta=risk_delta if toxic_count > 0 else None,
                    delta_color="inverse" if toxic_count > 0 else "normal",
                    help="계약서의 전반적인 위험도를 나타냅니다."
                )
            
            with metric_cols[1]:
                st.metric(
                    "발견된 독소조항 수",
                    f"{toxic_count} 건",
                    help="계약서에서 발견된 독소조항의 개수입니다."
                )
            
            with metric_cols[2]:
                st.metric(
                    "검토 기준",
                    review_standard,
                    help="이 계약서를 검토할 때 사용된 법률 기준입니다."
                )
            
            st.markdown("---")
            
            if not isinstance(toxic_clauses_list, list) or len(toxic_clauses_list) == 0:
                st.warning("⚠️ 독소조항이 있다고 판단되었지만, 구체적인 조항 목록이 없습니다.")
                if comment:
                    st.info(f"📝 **분석 결과:**\n\n{comment}")
            else:
                st.subheader("📖 독소조항 분석 만화")
                
                if comment:
                    st.warning(f"⚠️ **분석 결과:** {comment}")
                
                # 70% ~ 99%: DALL-E 만화 생성
                progress_bar.progress(0.7)
                status_text.text("🎨 DALL-E가 분석 결과를 시각화(만화 생성) 중입니다... (잠시만 기다려주세요)")
                
                # 전체 진행 상황 계산
                total_panels = sum(len(clause.get("시나리오", [])) for clause in toxic_clauses_list)
                current_panel = 0
                
                # 이미지 생성 및 표시
                base_prompt = "Cute flat vector art style, warm pastel colors, thick soft outlines. Cute white rabbit wearing a blue t-shirt (tenant) and Gray wolf wearing a black suit (landlord). Simple, soft background. No text in the image."
                
                # 각 독소조항에 대해 반복
                for clause_idx, toxic_clause in enumerate(toxic_clauses_list):
                    clause_title = toxic_clause.get("조항_제목", f"독소조항 {clause_idx + 1}")
                    scenario = toxic_clause.get("시나리오", [])
                    
                    if not isinstance(scenario, list) or len(scenario) != 4:
                        st.warning(f"⚠️ '{clause_title}'의 시나리오가 올바르지 않습니다. (4컷 필요)")
                        continue
                    
                    # 독소조항 제목 표시
                    st.header(f"🔴 {clause_title}")
                    
                    # 2x2 그리드를 위한 이미지와 대사 저장
                    panel_images = []
                    panel_dialogues = []
                    
                    # 각 패널에 대해 이미지 생성
                    for idx, panel in enumerate(scenario):
                        try:
                            panel_num = panel.get("panel", idx + 1)
                            desc_en = panel.get("desc_en", "")
                            dial_ko = panel.get("dial_ko", "")
                            
                            # 진행 상황 업데이트 (70% ~ 99% 범위)
                            current_panel += 1
                            # DALL-E 생성 진행률: 70% + (현재 패널 / 전체 패널) * 29%
                            dalle_progress = 0.7 + (current_panel / total_panels) * 0.29
                            progress_bar.progress(dalle_progress)
                            status_text.text(f"🎨 만화 생성 중... ({current_panel}/{total_panels}) - {clause_title}")
                            
                            # DALL-E 프롬프트 생성
                            dalle_prompt = f"{base_prompt} {desc_en}"
                            
                            # DALL-E 3로 이미지 생성 (재시도 및 오류 처리 포함)
                            image_url, error_msg = generate_dalle_image_with_retry(
                                openai_client, 
                                dalle_prompt,
                                max_retries=3
                            )
                            
                            if image_url:
                                panel_images.append((panel_num, image_url))
                                panel_dialogues.append(dial_ko)
                            else:
                                # 이미지 생성 실패 시 오류 메시지 표시
                                st.warning(f"⚠️ '{clause_title}' 패널 {panel_num} 생성 실패: {error_msg if error_msg else '알 수 없는 오류'}")
                                # 대체 이미지로 플레이스홀더 사용
                                panel_images.append((panel_num, None))
                                panel_dialogues.append(dial_ko)
                        
                        except Exception as e:
                            error_str = str(e)
                            # 콘텐츠 정책 위반 오류인지 확인
                            if 'content_policy_violation' in error_str.lower() or 'content filters' in error_str.lower():
                                st.warning(f"⚠️ '{clause_title}' 패널 {idx + 1} 생성 중 콘텐츠 정책 위반: 프롬프트가 DALL-E의 콘텐츠 필터에 걸렸습니다. 더 중립적인 표현으로 재시도합니다...")
                                # 재시도 로직이 이미 generate_dalle_image_with_retry에 포함되어 있으므로
                                # 여기서는 플레이스홀더만 추가
                                panel_images.append((idx + 1, None))
                                panel_dialogues.append(dial_ko)
                            else:
                                st.error(f"'{clause_title}' 패널 {idx + 1} 생성 중 오류: {error_str}")
                                panel_images.append((idx + 1, None))
                                panel_dialogues.append("")
                            continue
                    
                    # 2x2 그리드로 표시 (HTML 카드 디자인)
                    # 첫 번째 행 (패널 1, 2)
                    row1_cols = st.columns(2)
                    for col_idx in range(2):
                        if col_idx < len(panel_images):
                            with row1_cols[col_idx]:
                                panel_num, image_url = panel_images[col_idx]
                                dialogue_escaped = html.escape(panel_dialogues[col_idx] if col_idx < len(panel_dialogues) else "")
                                
                                if image_url:
                                    # 이미지가 있는 경우
                                    st.markdown(f'''
                                    <div style="
                                        border: 2px solid #333;
                                        border-radius: 10px;
                                        padding: 0;
                                        margin-bottom: 20px;
                                        overflow: hidden;
                                        background: white;
                                        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                                    ">
                                        <img src="{image_url}" style="width: 100%; display: block; margin: 0;" />
                                        <div style="
                                            padding: 12px;
                                            margin: 0;
                                            background: #f8f9fa;
                                            border-top: 1px solid #e0e0e0;
                                            font-size: 14px;
                                            color: #333;
                                            line-height: 1.5;
                                        ">
                                            <strong>패널 {panel_num}:</strong> {dialogue_escaped}
                                        </div>
                                    </div>
                                    ''', unsafe_allow_html=True)
                                else:
                                    # 이미지가 없는 경우 (플레이스홀더)
                                    st.markdown(f'''
                                    <div style="
                                        border: 2px dashed #999;
                                        border-radius: 10px;
                                        padding: 40px 20px;
                                        margin-bottom: 20px;
                                        background: #f8f9fa;
                                        text-align: center;
                                        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                                    ">
                                        <div style="font-size: 48px; margin-bottom: 10px;">⚠️</div>
                                        <div style="
                                            font-size: 14px;
                                            color: #666;
                                            margin-bottom: 12px;
                                        ">
                                            이미지 생성 실패
                                        </div>
                                        <div style="
                                            padding: 12px;
                                            margin: 0;
                                            background: white;
                                            border-radius: 5px;
                                            font-size: 14px;
                                            color: #333;
                                            line-height: 1.5;
                                        ">
                                            <strong>패널 {panel_num}:</strong> {dialogue_escaped}
                                        </div>
                                    </div>
                                    ''', unsafe_allow_html=True)
                    
                    # 두 번째 행 (패널 3, 4)
                    row2_cols = st.columns(2)
                    for col_idx in range(2):
                        panel_idx = col_idx + 2
                        if panel_idx < len(panel_images):
                            with row2_cols[col_idx]:
                                panel_num, image_url = panel_images[panel_idx]
                                dialogue_escaped = html.escape(panel_dialogues[panel_idx] if panel_idx < len(panel_dialogues) else "")
                                
                                if image_url:
                                    # 이미지가 있는 경우
                                    st.markdown(f'''
                                    <div style="
                                        border: 2px solid #333;
                                        border-radius: 10px;
                                        padding: 0;
                                        margin-bottom: 20px;
                                        overflow: hidden;
                                        background: white;
                                        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                                    ">
                                        <img src="{image_url}" style="width: 100%; display: block; margin: 0;" />
                                        <div style="
                                            padding: 12px;
                                            margin: 0;
                                            background: #f8f9fa;
                                            border-top: 1px solid #e0e0e0;
                                            font-size: 14px;
                                            color: #333;
                                            line-height: 1.5;
                                        ">
                                            <strong>패널 {panel_num}:</strong> {dialogue_escaped}
                                        </div>
                                    </div>
                                    ''', unsafe_allow_html=True)
                                else:
                                    # 이미지가 없는 경우 (플레이스홀더)
                                    st.markdown(f'''
                                    <div style="
                                        border: 2px dashed #999;
                                        border-radius: 10px;
                                        padding: 40px 20px;
                                        margin-bottom: 20px;
                                        background: #f8f9fa;
                                        text-align: center;
                                        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                                    ">
                                        <div style="font-size: 48px; margin-bottom: 10px;">⚠️</div>
                                        <div style="
                                            font-size: 14px;
                                            color: #666;
                                            margin-bottom: 12px;
                                        ">
                                            이미지 생성 실패
                                        </div>
                                        <div style="
                                            padding: 12px;
                                            margin: 0;
                                            background: white;
                                            border-radius: 5px;
                                            font-size: 14px;
                                            color: #333;
                                            line-height: 1.5;
                                        ">
                                            <strong>패널 {panel_num}:</strong> {dialogue_escaped}
                                        </div>
                                    </div>
                                    ''', unsafe_allow_html=True)
                    
                    # 각 독소조항 사이에 구분선 추가
                    if clause_idx < len(toxic_clauses_list) - 1:
                        st.markdown("---")
                
                # 100%: 분석 완료
                progress_bar.progress(1.0)
                status_text.text("✅ 분석 완료! 리포트를 생성합니다.")
                
                # 진행 상황 완료
                progress_bar.progress(1.0)
                status_text.empty()
                
                # 완료 메시지 및 풍선 효과
                st.markdown("---")
                st.success(f"🎉 총 {len(toxic_clauses_list)}개의 독소조항에 대한 만화 생성이 완료되었습니다!")
                st.balloons()
                
                # 상세 분석 내용 (Expander)
                st.markdown("---")
                with st.expander("📜 상세 법률 검토 내역 및 근거 보기 (클릭)", expanded=False):
                    review_date = datetime.now().strftime("%Y년 %m월 %d일 %H:%M")
                    
                    st.markdown(f"""
                    ### 📋 검토 개요
                    - **검토 일시:** {review_date}
                    - **검토 기준:** {review_standard}
                    - **검토 결과:** {len(toxic_clauses_list)}개의 독소조항 발견
                    - **종합 위험도:** {risk_level}
                    
                    ### ⚠️ 발견된 독소조항 상세
                    """)
                    
                    for idx, toxic_clause in enumerate(toxic_clauses_list, 1):
                        clause_title = toxic_clause.get("조항_제목", f"독소조항 {idx}")
                        category = toxic_clause.get("category", "기타")
                        original_text = toxic_clause.get("original_text", "")
                        standard_comparison = toxic_clause.get("standard_comparison", "")
                        risk_score = toxic_clause.get("risk_score", 0)
                        is_toxic = toxic_clause.get("is_toxic", True)
                        scenario = toxic_clause.get("시나리오", [])
                        
                        # 위험도 표시
                        risk_stars = "⭐" * risk_score if risk_score > 0 else "⭐"
                        
                        st.markdown(f"""
                        #### {idx}. {clause_title}
                        
                        **카테고리:** {category}  
                        **위험도:** {risk_stars} ({risk_score}/5점)  
                        **독소조항 여부:** {'🚨 독소조항' if is_toxic else '✅ 안전한 조항'}
                        
                        **계약서 원문 (Evidence):**
                        > "{original_text if original_text else '원문 인용 없음'}"
                        
                        **표준 계약서/법률과의 비교:**
                        {standard_comparison if standard_comparison else f'이 조항은 {review_standard}의 표준 규정과 비교했을 때 약한 당사자에게 불리하게 작성되었습니다.'}
                        
                        **법적 근거:**
                        - 표준 계약서/법률에서는 이러한 조항이 허용되지 않거나 제한됩니다.
                        - 계약서에 명시된 내용이 법적 기준을 위반할 수 있습니다.
                        
                        **권장 사항:**
                        - 해당 조항의 삭제 또는 수정을 요청하시기 바랍니다.
                        - 전문 변호사와 상담하여 구체적인 대응 방안을 마련하시기 바랍니다.
                        
                        ---
                        """)
                    
                    if comment:
                        st.markdown(f"""
                        ### 📝 종합 의견
                        {comment}
                        """)
                    
                    st.markdown("""
                    ### 💡 참고사항
                    - 이 리포트는 AI 기반 자동 분석 결과이며, 법적 조언을 대체하지 않습니다.
                    - 중요한 계약은 반드시 전문 변호사와 상담하시기 바랍니다.
                    - 계약서의 모든 조항을 꼼꼼히 검토하시기 바랍니다.
                    """)
            
    except Exception as e:
        st.error(f"❌ 오류가 발생했습니다: {str(e)}")
        st.exception(e)

# 하단 안내
st.markdown("---")
st.markdown("""
### ⚠️ 주의사항
- 이 도구는 참고용이며, 법적 조언을 대체하지 않습니다.
- 중요한 계약은 반드시 전문 변호사와 상담하세요.
- API 키는 안전하게 보관하세요.
""")

