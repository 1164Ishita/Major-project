"""
Streamlit App for Nail Condition Classification
---------------------------------------------
UPGRADED VERSION:
✓ Auto-detects model input size (128×128 or 224×224)
✓ Shows confidence scores for all classes
✓ Better UI with probability bars
✓ Enhanced disease information
✓ Medical disclaimer

Upload a nail image to predict whether it is healthy
or affected by one of six nail conditions.
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# -----------------------------
# 1️⃣ Configuration
# -----------------------------
MODEL_PATH = os.path.join(PROJECT_ROOT, 'model', 'best_model.h5')
CLASS_INDICES_PATH = os.path.join(PROJECT_ROOT, 'model', 'class_indices.json')

# Load class order from training (CRITICAL - must match training!)
def load_class_names():
    """Load class names in the correct order from training"""
    try:
        import json
        if os.path.exists(CLASS_INDICES_PATH):
            with open(CLASS_INDICES_PATH, 'r') as f:
                class_indices = json.load(f)
            
            # Create ordered list: index -> class name
            sorted_classes= sorted(class_indices.items(), key=lambda x: x[1])
            class_names = [class_name for class_name, index in sorted_classes]
            for name, idx in class_indices.items():
                # Format name: "blue_finger" -> "Blue Finger"
                formatted_name = name.replace('_', ' ').title()
                class_names[idx] = formatted_name
            
            print(f"✅ Loaded class order from training:")
            for idx, name in enumerate(class_names):
                print(f"   [{idx}] {name}")
            
            return class_names
    except Exception as e:
        print(f"⚠️ Could not load class_indices.json: {e}")
    
    # Fallback to manual order (MUST match your training folder order!)
    print("⚠️ Using fallback class order - may be incorrect!")
    return class_names

CLASS_NAMES = load_class_names()

# Map internal model names to display names
CLASS_NAME_MAPPING = {
    "Acral_Lentiginous_Melanoma": "Acral Lentiginous Melanoma",
    "acral_lentiginous_melanoma": "Acral Lentiginous Melanoma",
    "Blue_Finger": "Blue Finger",
    "blue_finger": "Blue Finger",
    "Clubbing": "Clubbing",
    "clubbing": "Clubbing",
    "Healthy_Nail": "Healthy Nail",
    "healthy_nail": "Healthy Nail",
    "Onychogryphosis": "Onychogryphosis",
    "onychogryphosis": "Onychogryphosis",
    "Pitting": "Pitting",
    "pitting": "Pitting"
}

# -----------------------------
# 2️⃣ Enhanced Disease Information
# -----------------------------
disease_info = {
    "Acral Lentiginous Melanoma": {
        "severity": "🔴 CRITICAL",
        "description": "A serious form of melanoma (skin cancer) that appears on nails, palms, or soles. It often presents as a dark streak or pigmentation under the nail. Early detection is crucial for successful treatment.",
        "symptoms": [
            "Dark brown or black streak under the nail",
            "Pigmentation that extends to surrounding skin",
            "Nail deformity or splitting",
            "Bleeding or ulceration"
        ],
        "treatment": [
            "⚠️ SEEK IMMEDIATE MEDICAL ATTENTION",
            "Dermatologist evaluation and biopsy",
            "Surgical removal if confirmed",
            "Regular skin examinations",
            "Monitor for changes in size/color"
        ],
        "tips": [
            "Do not delay seeking medical care",
            "Document changes with photos",
            "Avoid nail trauma",
            "Protect from UV exposure"
        ]
    },
    "Blue Finger": {
        "severity": "🟡 MODERATE",
        "description": "Bluish discoloration of the nail or fingertip caused by reduced oxygen in the blood (cyanosis) or poor circulation. Can indicate respiratory or circulatory issues.",
        "symptoms": [
            "Blue or purple discoloration",
            "Cold fingertips",
            "Numbness or tingling",
            "May affect multiple fingers"
        ],
        "treatment": [
            "Warm up hands gently",
            "Improve circulation with movement",
            "Consult doctor if persistent",
            "Check for underlying conditions",
            "Maintain proper hydration"
        ],
        "tips": [
            "Avoid cold exposure",
            "Quit smoking",
            "Exercise regularly",
            "Wear warm gloves in cold weather"
        ]
    },
    "Clubbing": {
        "severity": "🟠 SERIOUS",
        "description": "Enlargement of the fingertips with curved, bulbous nails. Often indicates chronic heart or lung disease, though can have other causes. The angle between nail and nail bed increases.",
        "symptoms": [
            "Swollen, rounded fingertips",
            "Curved nails (like an upside-down spoon)",
            "Soft, spongy nail bed",
            "Increased angle at nail base"
        ],
        "treatment": [
            "Treat underlying condition (heart/lung)",
            "Medical evaluation required",
            "Oxygen therapy if needed",
            "Regular monitoring",
            "Lifestyle modifications"
        ],
        "tips": [
            "Avoid smoking",
            "Monitor oxygen levels",
            "Regular cardiac/pulmonary checkups",
            "Maintain healthy lifestyle"
        ]
    },
    "Healthy Nail": {
        "severity": "🟢 HEALTHY",
        "description": "Nails are smooth, pink, and free of ridges, discoloration, or deformities. This indicates good overall health and proper nail care.",
        "symptoms": [
            "Smooth, even surface",
            "Pink nail bed",
            "No discoloration",
            "Firm, not brittle"
        ],
        "treatment": [
            "Continue current nail care routine",
            "Maintain good hygiene",
            "Keep nails trimmed and clean",
            "Moisturize regularly"
        ],
        "tips": [
            "Trim nails straight across",
            "Avoid harsh chemicals",
            "Wear gloves for cleaning",
            "Stay hydrated",
            "Eat a balanced diet with biotin"
        ]
    },
    "Onychogryphosis": {
        "severity": "🟡 MODERATE",
        "description": "Abnormally thick, curved nails resembling a ram's horn. Usually caused by repeated trauma, neglect, poor circulation, or fungal infection. More common in elderly individuals.",
        "symptoms": [
            "Extremely thick nails",
            "Curved or twisted growth",
            "Yellow or brown discoloration",
            "Difficult to trim"
        ],
        "treatment": [
            "Professional trimming by podiatrist",
            "Soak nails in warm water before trimming",
            "Antifungal treatment if infection present",
            "Regular professional care",
            "Proper footwear"
        ],
        "tips": [
            "Regular nail care appointments",
            "Avoid tight shoes",
            "Keep feet dry",
            "Use antifungal powder if needed"
        ]
    },
    "Pitting": {
        "severity": "🟡 MODERATE",
        "description": "Small depressions or dents on the nail surface, resembling ice pick marks. Commonly associated with psoriasis, eczema, or other inflammatory conditions.",
        "symptoms": [
            "Multiple small depressions in nail",
            "Can affect one or all nails",
            "May have rough texture",
            "Sometimes associated with skin conditions"
        ],
        "treatment": [
            "Treat underlying condition (psoriasis/eczema)",
            "Dermatologist consultation",
            "Topical treatments",
            "Avoid trauma to nails",
            "Moisturize regularly"
        ],
        "tips": [
            "Use gentle nail care products",
            "Avoid harsh manicures",
            "Keep nails short",
            "Manage stress (can trigger psoriasis)",
            "Follow prescribed treatment plan"
        ]
    }
}

# -----------------------------
# 3️⃣ Load Model with Auto-Detection
# -----------------------------
@st.cache_resource
def load_model():
    """Load model and detect input size"""
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model not found at: {MODEL_PATH}")
        st.info("Please train the model first by running: python scripts/train_model.py")
        st.stop()
    
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()
    
    # Auto-detect expected input size from model
    input_shape = model.input_shape
    img_size = input_shape[1]  # Width (assuming square images)
    
    # Debug info
    print(f"Model loaded successfully!")
    print(f"Input shape: {input_shape}")
    print(f"Detected image size: {img_size}x{img_size}")
    
    return model, img_size

model, IMG_SIZE = load_model()

# Display model info in sidebar
print(f"Using image size: {IMG_SIZE}x{IMG_SIZE}")

# -----------------------------
# 4️⃣ Helper Functions
# -----------------------------
def preprocess_image(image, target_size):
    """
    Converts an uploaded image into a model-compatible array.
    Automatically uses the correct size based on the model.
    """
    image = image.convert('RGB')
    image = image.resize((target_size, target_size))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def get_severity_color(severity):
    """Return color based on severity level"""
    colors = {
        "🔴 CRITICAL": "#ff4b4b",
        "🟠 SERIOUS": "#ffa500",
        "🟡 MODERATE": "#ffcc00",
        "🟢 HEALTHY": "#00cc00"
    }
    return colors.get(severity, "#808080")

# -----------------------------
# 5️⃣ Streamlit Interface
# -----------------------------
st.set_page_config(
    page_title="Nail Condition Detection AI", 
    page_icon="🩺", 
    layout="wide"
)

# Header
st.title("🩺 AI-Powered Nail Condition Detection")
st.markdown("""
<style>
.big-font {
    font-size:18px !important;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.write("Upload a clear photo of your nail to detect possible conditions and get treatment recommendations.")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About This Tool")
    st.info(f"""
    **Model Information:**
    - Input Size: {IMG_SIZE}×{IMG_SIZE}
    - Classes: {len(CLASS_NAMES)}
    - Model Type: {'Transfer Learning' if IMG_SIZE == 224 else 'Simple CNN'}
    
    **Conditions Detected:**
    - Acral Lentiginous Melanoma
    - Blue Finger
    - Clubbing
    - Healthy Nail
    - Onychogryphosis
    - Pitting
    """)
    
    st.warning("""
    ⚠️ **Medical Disclaimer**
    
    This tool is for educational purposes only and should NOT replace professional medical advice. 
    
    Always consult a healthcare provider for diagnosis and treatment.
    """)
    
    st.markdown("---")
    st.caption("Made with ❤️ for nail health awareness")

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose a nail image (JPG/PNG):", 
        type=["jpg", "jpeg", "png"],
        help="Take a clear, well-lit photo of the nail"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="📸 Uploaded Image", use_container_width=True)
        
        # Image quality tips
        with st.expander("📷 Tips for Best Results"):
            st.write("""
            - Use good lighting (natural daylight is best)
            - Focus clearly on the nail
            - Avoid shadows and reflections
            - Clean the nail before photographing
            - Take photo from directly above
            """)

with col2:
    if uploaded_file is not None:
        st.subheader("🔍 Analysis")
        
        if st.button("🔬 Analyze Nail Condition", use_container_width=True):
            with st.spinner("Analyzing image using AI... please wait ⏳"):
                # Debug: Show what size we're using
                st.write(f"*Processing image at {IMG_SIZE}×{IMG_SIZE} resolution...*")
                
                # Preprocess and predict
                img_array = preprocess_image(image, IMG_SIZE)
                
                # Debug: Show array info
                st.write(f"*Image array shape: {img_array.shape}*")
                st.write(f"*Pixel value range: [{img_array.min():.3f}, {img_array.max():.3f}]*")
                
                predictions = model.predict(img_array, verbose=0)
                
                # Debug: Show raw predictions
                st.write("*Raw predictions:*")
                for i, class_name in enumerate(CLASS_NAMES):
                    st.write(f"  {class_name}: {predictions[0][i]:.6f}")
                
                # Get prediction results
                predicted_idx = np.argmax(predictions[0])
                predicted_class = CLASS_NAMES[predicted_idx]
                confidence = predictions[0][predicted_idx] * 100
                
                # Sort all predictions
                sorted_indices = np.argsort(predictions[0])[::-1]
                
            # Display main prediction
            severity = disease_info[predicted_class]["severity"]
            severity_color = get_severity_color(severity)
            
            st.markdown(f"""
            <div style="padding: 20px; border-radius: 10px; background-color: {severity_color}20; border-left: 5px solid {severity_color};">
                <h2 style="color: {severity_color}; margin: 0;">
                    {predicted_class}
                </h2>
                <p style="font-size: 18px; margin: 5px 0;">
                    <strong>Confidence:</strong> {confidence:.2f}%
                </p>
                <p style="margin: 5px 0;">
                    <strong>Severity:</strong> {severity}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show confidence for all classes
            st.markdown("### 📊 Confidence Distribution")
            for idx in sorted_indices:
                class_name = CLASS_NAMES[idx]
                prob = float(predictions[0][idx]) * 100
                prob_normalized = float(predictions[0][idx])
                
                # Ensure value is between 0 and 1 for progress bar
                prob_normalized = max(0.0, min(1.0, prob_normalized))
                
                # Display class name and percentage above progress bar
                st.write(f"**{class_name}:** {prob:.2f}%")
                st.progress(prob_normalized)
            
            # Warning for low confidence
            if confidence < 60:
                st.warning("""
                ⚠️ **Low Confidence Prediction**
                
                The model is not very confident about this prediction. 
                Consider:
                - Taking a clearer photo
                - Ensuring good lighting
                - Consulting a healthcare professional
                """)

# Full-width detailed information section
if uploaded_file is not None and 'predicted_class' in locals():
    st.markdown("---")
    st.header("📖 Detailed Information")
    
    info = disease_info[predicted_class]
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Description", "🩺 Symptoms", "💊 Treatment", "💡 Tips"])
    
    with tab1:
        st.markdown(f"**Severity Level:** {info['severity']}")
        st.write(info['description'])
    
    with tab2:
        st.markdown("**Common Symptoms:**")
        for symptom in info['symptoms']:
            st.write(f"• {symptom}")
    
    with tab3:
        st.markdown("**Recommended Actions:**")
        for treatment in info['treatment']:
            st.write(f"• {treatment}")
    
    with tab4:
        st.markdown("**Helpful Tips:**")
        for tip in info['tips']:
            st.write(f"• {tip}")
    
    # Action recommendations based on condition
    st.markdown("---")
    st.subheader("🎯 Next Steps")
    
    if predicted_class == "Healthy Nail":
        st.success("""
        ✅ **Your nail appears healthy!**
        
        Continue maintaining good nail hygiene and care. Regular self-examinations 
        can help catch any changes early.
        """)
    elif predicted_class == "Acral Lentiginous Melanoma":
        st.error("""
        🚨 **URGENT: Seek Medical Attention Immediately**
        
        This condition requires immediate evaluation by a dermatologist. 
        Do not delay in getting professional medical care.
        
        Schedule an appointment today.
        """)
    else:
        st.warning("""
        ⚠️ **Consult a Healthcare Professional**
        
        While this AI can identify potential conditions, only a qualified healthcare 
        provider can provide accurate diagnosis and treatment.
        
        Please schedule an appointment with a dermatologist or podiatrist.
        """)

# Footer
st.markdown("---")
st.caption("""
**Disclaimer:** This AI tool provides educational insights and general information only. 
It is NOT a substitute for professional medical advice, diagnosis, or treatment. 
Always seek the advice of your physician or other qualified health provider with any 
questions you may have regarding a medical condition. Never disregard professional 
medical advice or delay in seeking it because of something you have read on this tool.
""")

# Additional info section at bottom
with st.expander("📚 Learn More About Nail Health"):
    st.markdown("""
    ### General Nail Health Tips
    
    **Daily Care:**
    - Keep nails clean and dry
    - Trim regularly with clean tools
    - Moisturize hands and nails
    - Avoid biting or picking nails
    
    **Diet & Nutrition:**
    - Adequate protein intake
    - Biotin supplements (consult doctor)
    - Stay hydrated
    - Balanced diet with vitamins
    
    **When to See a Doctor:**
    - Persistent discoloration
    - Painful nails
    - Sudden changes in nail appearance
    - Signs of infection
    - Any concerning symptoms
    
    **Prevention:**
    - Protect nails from trauma
    - Wear gloves for cleaning
    - Avoid harsh chemicals
    - Regular health checkups
    - Monitor for changes
    """)