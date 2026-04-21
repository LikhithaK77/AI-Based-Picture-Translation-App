# writefile app.py
import streamlit as st
from PIL import Image
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from deep_translator import GoogleTranslator
import time

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="OCR Vision AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# Custom CSS for Beautiful UI
# ---------------------------------
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .app-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        margin-bottom: 30px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }

    .app-header h1 {
        color: white;
        font-size: 3em;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }

    .app-header p {
        color: #f0f0f0;
        font-size: 1.2em;
        margin: 10px 0 0 0;
    }

    .feature-card {
        background: white;
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        border-left: 5px solid #667eea;
    }

    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 30px;
        font-size: 16px;
        font-weight: bold;
        transition: all 0.3s;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }

    .success-msg {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
    }

    .stats-container {
        display: flex;
        justify-content: space-around;
        margin: 20px 0;
    }

    .stat-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        min-width: 150px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }

    .stat-number {
        font-size: 2.5em;
        font-weight: bold;
        margin: 10px 0;
    }

    mark {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------
# Language Configuration
# ---------------------------------
LANGUAGE_CODES = {
    'English': 'en',
    'Hindi': 'hi',
    'Telugu': 'te',
    'Spanish': 'es',
    'French': 'fr',
    'German': 'de',
    'Chinese': 'zh-CN',
    'Japanese': 'ja',
    'Korean': 'ko',
    'Arabic': 'ar',
    'Russian': 'ru',
    'Portuguese': 'pt',
    'Italian': 'it',
    'Tamil': 'ta',
    'Bengali': 'bn',
    'Marathi': 'mr'
}

# ---------------------------------
# Sidebar
# ---------------------------------
with st.sidebar:
    st.markdown("# 🔍 OCR Vision AI")
    st.markdown("---")

    st.markdown("### ⚙️ Settings")
    st.markdown("#### 🤖 Model Configuration")
    max_tokens = st.slider("Max Tokens", 20, 100, 50)

    st.markdown("---")
    st.markdown("#### 🌐 Translation Settings")
    enable_translation = st.checkbox("Enable Translation", value=True)

    if enable_translation:
        target_language = st.selectbox(
            "Target Language",
            options=list(LANGUAGE_CODES.keys()),
            index=1
        )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    **OCR Vision AI** uses AI to:
    - 📸 Extract text from images
    - 🌍 Translate to 15+ languages
    - 🔎 Search within text
    - 🎨 Support Hindi & English

    **Powered by:**
    - Qwen2-VL-2B-Instruct
    - Google Translator
    - GPU Acceleration
    """)

    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    if 'images_processed' not in st.session_state:
        st.session_state.images_processed = 0
    if 'translations_done' not in st.session_state:
        st.session_state.translations_done = 0

    st.metric("Images Processed", st.session_state.images_processed)
    st.metric("Translations", st.session_state.translations_done)

    st.markdown("---")
    st.markdown("Made with ❤️")

# ---------------------------------
# Load Model
# ---------------------------------
@st.cache_resource
def load_model():
    if not torch.cuda.is_available():
        st.warning("⚠️ GPU not detected. Running on CPU")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    ).to(device).eval()

    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        trust_remote_code=True
    )

    return model, processor, device

def process_vision_info(messages):
    image_inputs = []
    for msg in messages:
        for item in msg["content"]:
            if item["type"] == "image":
                image_inputs.append(item["image"])
    return image_inputs, None

def extract_text_from_image(image, model, processor, device, max_new_tokens):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Extract all text from this image, including both Hindi and English."}
            ]
        }
    ]

    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[prompt], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    generated_ids = generated_ids[:, inputs.input_ids.shape[1]:]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return " ".join(output_text)

def translate_text(text, target_lang_code):
    try:
        translator = GoogleTranslator(source='auto', target=target_lang_code)
        return translator.translate(text)
    except Exception as e:
        return f"Translation error: {str(e)}"

def highlight_text(text, keyword):
    if not keyword:
        return text
    import re
    pattern = re.compile(re.escape(keyword), re.IGNORECASE)
    return pattern.sub(f"<mark>{keyword}</mark>", text)

# ---------------------------------
# Main Header
# ---------------------------------
st.markdown("""
    <div class="app-header">
        <h1>🔍 OCR Vision AI</h1>
        <p>Extract Text & Translate with AI Power</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------
# Main Content
# ---------------------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="📸 Uploaded Image", use_container_width=True)

with col2:
    if uploaded_file:
        st.markdown("### ⚡ Processing")

        if st.button("🚀 Extract Text", use_container_width=True):
            with st.spinner("🔄 AI is analyzing..."):
                progress_bar = st.progress(0)
                progress_bar.progress(20)
                model, processor, device = load_model()
                progress_bar.progress(50)
                start_time = time.time()
                extracted_text = extract_text_from_image(image, model, processor, device, max_tokens)
                end_time = time.time()
                progress_bar.progress(100)
                time.sleep(0.5)
                progress_bar.empty()

                st.session_state.extracted_text = extracted_text
                st.session_state.processing_time = end_time - start_time
                st.session_state.images_processed += 1

                st.markdown(f'<div class="success-msg">✅ Extracted in {st.session_state.processing_time:.2f}s!</div>', unsafe_allow_html=True)

# ---------------------------------
# Results
# ---------------------------------
if 'extracted_text' in st.session_state:
    st.markdown("---")
    st.markdown("## 📝 Results")

    tab1, tab2, tab3 = st.tabs(["📄 Extracted Text", "🌐 Translation", "🔎 Search"])

    with tab1:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### Original Text")
        st.text_area("Extracted Content", st.session_state.extracted_text, height=200, key="original_text")

        word_count = len(st.session_state.extracted_text.split())
        char_count = len(st.session_state.extracted_text)

        st.markdown(f"""
            <div class="stats-container">
                <div class="stat-box"><div>Words</div><div class="stat-number">{word_count}</div></div>
                <div class="stat-box"><div>Characters</div><div class="stat-number">{char_count}</div></div>
                <div class="stat-box"><div>Time</div><div class="stat-number">{st.session_state.processing_time:.2f}s</div></div>
            </div>
        """, unsafe_allow_html=True)

        if st.button("📋 Copy to Clipboard", key="copy_original"):
            st.code(st.session_state.extracted_text, language=None)
        st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### Translation")

        if enable_translation:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.info(f"🌍 Translating to: **{target_language}**")
            with col2:
                if st.button("🔄 Translate", use_container_width=True):
                    with st.spinner(f"Translating..."):
                        translated_text = translate_text(st.session_state.extracted_text, LANGUAGE_CODES[target_language])
                        st.session_state.translated_text = translated_text
                        st.session_state.translations_done += 1

            if 'translated_text' in st.session_state:
                st.success("✅ Translation complete!")
                st.text_area(f"Text in {target_language}", st.session_state.translated_text, height=200, key="translated_text")
                if st.button("📋 Copy Translation", key="copy_translated"):
                    st.code(st.session_state.translated_text, language=None)
        else:
            st.warning("⚠️ Translation disabled. Enable in sidebar.")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### Search Text")
        search_query = st.text_input("🔎 Enter search term", placeholder="Type to search...")

        if search_query:
            highlighted = highlight_text(st.session_state.extracted_text, search_query)
            count = st.session_state.extracted_text.lower().count(search_query.lower())

            if count > 0:
                st.success(f"✅ Found **{count}** occurrence(s)")
                st.markdown(highlighted, unsafe_allow_html=True)
            else:
                st.warning(f"⚠️ No matches found")
        else:
            st.info("💡 Enter a search term")
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown('<div style="text-align: center; color: white; padding: 20px;"><p style="font-size: 1.2em;">🚀 Powered by Qwen2-VL & Deep Translator</p></div>', unsafe_allow_html=True)