
import streamlit as st
from transformers import pipeline
from PIL import Image
import io

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ImageVision AI | Image Recognition",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. SESSION STATE
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "predictions" not in st.session_state:
    st.session_state.predictions = None

if "image_bytes" not in st.session_state:
    st.session_state.image_bytes = None


def navigate(page):
    st.session_state.page = page


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #080d1b;
    color: #ffffff;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* NAVIGATION */

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #a78bfa;
    letter-spacing: -1px;
    padding-top: 7px;
}

.brand span {
    color: white;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(110deg, #7049e8, #9b4de0);
    color: white;
    border: 1px solid #8d6af0;
    border-radius: 12px;
    min-height: 44px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #8c68ff, #b65af1);
    color: white;
    border-color: #c4b5fd;
    transform: translateY(-2px);
}

/* HERO SECTION */

.hero {
    text-align: center;
    padding: 85px 25px;
    margin-top: 25px;
    border-radius: 28px;
    border: 1px solid #40376c;
    background:
        radial-gradient(ellipse at 50% 0%, #50328c 0%, transparent 60%),
        linear-gradient(140deg, #191d3a, #10172b);
}

.hero-tag {
    display: inline-block;
    padding: 9px 17px;
    border-radius: 30px;
    color: #d7c8ff;
    background: #302653;
    border: 1px solid #6650a0;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero-title {
    font-size: clamp(40px, 6vw, 68px);
    line-height: 1.13;
    font-weight: 800;
    letter-spacing: -2px;
    margin-top: 25px;
}

.gradient-text {
    background: linear-gradient(90deg, #a78bfa, #e879f9, #7dd3fc);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero-description {
    max-width: 700px;
    margin: 20px auto 0;
    color: #b7c2d8;
    font-size: 16px;
    line-height: 1.9;
}

/* SECTION HEADINGS */

.section-title {
    text-align: center;
    font-size: 32px;
    font-weight: 800;
    margin-top: 65px;
    letter-spacing: -1px;
}

.section-subtitle {
    text-align: center;
    color: #a1aec5;
    font-size: 14px;
    margin-top: 10px;
    margin-bottom: 30px;
}

/* FEATURE CARDS */

.feature-card {
    background: linear-gradient(145deg, #18223a, #11192c);
    border: 1px solid #2d3b5b;
    border-radius: 20px;
    padding: 25px;
    min-height: 200px;
    margin-bottom: 15px;
    transition: 0.25s;
}

.feature-card:hover {
    border-color: #9372f5;
    transform: translateY(-4px);
}

.feature-icon {
    width: 52px;
    height: 52px;
    border-radius: 15px;
    background: #302653;
    border: 1px solid #6550a0;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
}

.feature-card h3 {
    color: white;
    font-size: 18px;
    margin-top: 18px;
}

.feature-card p {
    color: #aab6cd;
    font-size: 13px;
    line-height: 1.8;
}

/* STEP CARDS */

.step-card {
    background: #141e33;
    border: 1px solid #2d3b5b;
    padding: 23px;
    border-radius: 17px;
    min-height: 145px;
}

.step-number {
    color: #b49aff;
    font-weight: 800;
    font-size: 13px;
}

.step-card h3 {
    color: white;
    font-size: 17px;
    margin-top: 12px;
}

.step-card p {
    color: #aab6cd;
    font-size: 13px;
    line-height: 1.7;
}

/* RECOGNITION PANEL */

.recognition-panel {
    background: linear-gradient(145deg, #191f3b, #121a2d);
    border: 1px solid #50427b;
    border-radius: 22px;
    padding: 27px;
}

.stTextInput input {
    background: #10182a;
    color: white;
}

.stFileUploader {
    background: #10182a;
    border: 1px dashed #63539a;
    border-radius: 15px;
    padding: 10px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8794ac;
    padding: 55px 10px 15px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. AI MODEL
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model():
    return pipeline(
        "image-classification",
        model="google/vit-base-patch16-224"
    )


# ==========================================
# 5. REUSABLE HERO
# ==========================================

def show_hero(tag, title, gradient, description):

    st.html(f"""
    <div class="hero">
        <div class="hero-tag">{tag}</div>

        <div class="hero-title">
            {title}<br>
            <span class="gradient-text">{gradient}</span>
        </div>

        <div class="hero-description">
            {description}
        </div>
    </div>
    """)


# ==========================================
# 6. NAVIGATION BAR
# ==========================================

nav1, nav2, nav3, nav4 = st.columns([2.5, 1, 1, 1.6])

with nav1:
    st.markdown(
        '<div class="brand">✦ IMAGE<span>VISION AI</span></div>',
        unsafe_allow_html=True
    )

with nav2:
    st.button(
        "Home",
        key="nav_home",
        use_container_width=True,
        on_click=navigate,
        args=("Home",)
    )

with nav3:
    st.button(
        "Features",
        key="nav_features",
        use_container_width=True,
        on_click=navigate,
        args=("Features",)
    )

with nav4:
    st.button(
        "🔍 Image Recognition",
        key="nav_recognition",
        use_container_width=True,
        on_click=navigate,
        args=("Recognition",)
    )

st.markdown("---")


# ==========================================
# 7. HOME PAGE
# ==========================================

if st.session_state.page == "Home":

    show_hero(
        "✦ POWERED BY ARTIFICIAL INTELLIGENCE",
        "See Beyond The Image.",
        "Discover With AI.",
        "Upload any image and let artificial intelligence "
        "analyze its contents. Get intelligent predictions "
        "with confidence scores in seconds."
    )

    st.markdown("""
    <div class="section-title">Intelligence Behind Every Image</div>
    <div class="section-subtitle">
        Powerful computer vision tools in one simple workspace.
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    features = [
        ("🧠", "AI Image Analysis",
         "Analyze uploaded images using a pretrained Vision Transformer model."),
        ("🎯", "Smart Predictions",
         "Discover the most likely objects and categories in your image."),
        ("📊", "Confidence Scores",
         "View prediction confidence percentages for the top results.")
    ]

    for col, item in zip([c1, c2, c3], features):
        with col:
            st.html(f"""
            <div class="feature-card">
                <div class="feature-icon">{item[0]}</div>
                <h3>{item[1]}</h3>
                <p>{item[2]}</p>
            </div>
            """)

    st.markdown("""
    <div class="section-title">How It Works</div>
    <div class="section-subtitle">
        Get image predictions in three simple steps.
    </div>
    """, unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)

    steps = [
        ("01", "Upload Image", "Choose a JPG, JPEG or PNG image."),
        ("02", "AI Analysis", "Our vision model analyzes the image."),
        ("03", "View Results", "Explore the top predictions and scores.")
    ]

    for col, item in zip([s1, s2, s3], steps):
        with col:
            st.html(f"""
            <div class="step-card">
                <div class="step-number">STEP {item[0]}</div>
                <h3>{item[1]}</h3>
                <p>{item[2]}</p>
            </div>
            """)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🚀 Start Image Recognition", use_container_width=True):
        navigate("Recognition")
        st.rerun()


# ==========================================
# 8. FEATURES PAGE
# ==========================================

elif st.session_state.page == "Features":

    show_hero(
        "✦ EXPLORE OUR TECHNOLOGY",
        "Smart Vision.",
        "Powerful AI.",
        "Discover how ImageVision AI uses computer vision "
        "and deep learning to understand images."
    )

    st.markdown("""
    <div class="section-title">Our Core Features</div>
    <div class="section-subtitle">
        Designed for simple and intelligent image analysis.
    </div>
    """, unsafe_allow_html=True)

    feature_items = [
        ("🧠", "Vision Transformer",
         "Uses a pretrained Google ViT image classification model."),
        ("🖼️", "Image Upload",
         "Upload supported JPG, JPEG and PNG images."),
        ("⚡", "Fast Analysis",
         "Get predictions after the model has loaded."),
        ("🎯", "Top 5 Predictions",
         "View the five highest-scoring image categories."),
        ("📈", "Confidence Percentage",
         "See how confident the model is for each prediction."),
        ("🔒", "Simple Workflow",
         "No account or login is needed to try the application.")
    ]

    for start in range(0, len(feature_items), 3):

        cols = st.columns(3)

        for col, item in zip(cols, feature_items[start:start + 3]):

            with col:
                st.html(f"""
                <div class="feature-card">
                    <div class="feature-icon">{item[0]}</div>
                    <h3>{item[1]}</h3>
                    <p>{item[2]}</p>
                </div>
                """)

    st.markdown("""
    <div class="section-title">Technology Stack</div>
    <div class="section-subtitle">
        The technologies behind this project.
    </div>
    """, unsafe_allow_html=True)

    tech1, tech2, tech3, tech4 = st.columns(4)

    techs = [
        ("🐍", "Python"),
        ("🌐", "Streamlit"),
        ("🔥", "PyTorch"),
        ("🤗", "Transformers")
    ]

    for col, tech in zip([tech1, tech2, tech3, tech4], techs):
        with col:
            st.html(f"""
            <div class="feature-card" style="text-align:center;min-height:110px;">
                <div style="font-size:28px;">{tech[0]}</div>
                <h3>{tech[1]}</h3>
            </div>
            """)

    if st.button("🔍 Try Image Recognition", use_container_width=True):
        navigate("Recognition")
        st.rerun()


# ==========================================
# 9. IMAGE RECOGNITION PAGE
# ==========================================

elif st.session_state.page == "Recognition":

    show_hero(
        "✦ AI IMAGE CLASSIFICATION STUDIO",
        "Upload Your Image.",
        "Discover Its World.",
        "Choose an image and let our AI model identify "
        "the most likely objects and categories."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="section-title" style="margin-top:10px;">
        Image Recognition Workspace
    </div>
    <div class="section-subtitle">
        Upload an image to start AI analysis.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="recognition-panel">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📁 Choose your image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Your Uploaded Image",
            use_container_width=True
        )

        st.success("Image uploaded successfully!")

        if st.button("🔍 Analyze Image with AI", use_container_width=True):

            try:

                with st.spinner(
                    "Loading AI model and analyzing your image..."
                ):

                    classifier = load_model()

                    predictions = classifier(image)

                    st.session_state.predictions = predictions
                    st.session_state.image_bytes = uploaded_file.getvalue()

                st.success("Image analysis completed successfully!")

            except Exception as error:
                st.error(f"Recognition error: {error}")

    else:
        st.info("Please upload an image to begin.")

    st.markdown("</div>", unsafe_allow_html=True)


    # ======================================
    # 10. DISPLAY RESULTS
    # ======================================

    if st.session_state.predictions is not None:

        st.markdown("""
        <div class="section-title" style="margin-top:40px;">
            🎯 Recognition Results
        </div>
        <div class="section-subtitle">
            Here are the top AI predictions for your image.
        </div>
        """, unsafe_allow_html=True)

        results = st.session_state.predictions

        for index, result in enumerate(results[:5]):

            label = result["label"]
            score = float(result["score"])

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(f"**{index + 1}. {label}**")

            with col2:
                st.markdown(f"**{score * 100:.2f}%**")

            st.progress(score)

        st.caption(
            "Confidence scores represent the model's estimated "
            "probability for each predicted class."
        )

        if st.button("🔄 Analyze Another Image", use_container_width=True):

            st.session_state.predictions = None
            st.session_state.image_bytes = None
            st.rerun()


# ==========================================
# 11. FOOTER
# ==========================================

st.html("""
<div class="footer">
    <h2 style="color:#a78bfa;">✦ IMAGEVISION AI</h2>
    See Beyond The Image. Discover With AI.<br><br>
    Built with Python · Streamlit · PyTorch · Hugging Face<br>
    © 2026 ImageVision AI. All rights reserved.
</div>
""")
