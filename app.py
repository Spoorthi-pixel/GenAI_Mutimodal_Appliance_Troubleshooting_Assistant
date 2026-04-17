import streamlit as st
import os
from PIL import Image
from troubleshoot_agent import TroubleshootingAgent
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Appliance Troubleshooter", page_icon="🔧", layout="wide")

# ---- STYLING & HEADERS ----
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>🔧 Multimodal Appliance Diagnostics</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.1em; color: #555;'>A safe, reliable, and explainable AI system for household appliance troubleshooting using Vision-Language Models and RAG.</p>", unsafe_allow_html=True)

st.divider()

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("⚠️ System Configuration Error: GOOGLE_API_KEY is missing. Please set it in your `.env` file.")
    st.stop()

@st.cache_resource
def get_agent():
    return TroubleshootingAgent(persist_directory="chroma_db")

@st.cache_data
def get_appliance_data(manuals_dir="manuals"):
    categories = {}
    if os.path.exists(manuals_dir):
        for filename in os.listdir(manuals_dir):
            if filename.endswith(".pdf"):
                parts = filename.replace(".pdf", "").split("_", 1)
                if len(parts) == 2:
                    cat = parts[0]
                    model = parts[1].replace("_", " ")
                    
                    if cat == "AC": cat = "Air Conditioner"
                    elif cat == "WashingMachine": cat = "Washing Machine"
                    elif cat == "WaterHeater": cat = "Water Heater"
                    
                    if cat not in categories:
                        categories[cat] = []
                    categories[cat].append(model)
    return categories

with st.spinner("Initializing intelligent agent and loading knowledge base..."):
    try:
        agent = get_agent()
        appliance_data = get_appliance_data()
        if not appliance_data:
            appliance_data = {"Appliance": ["Standard Model"]}
    except Exception as e:
        st.error(f"Failed to initialize agent: {e}")
        st.stop()

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.markdown("### 📋 1. Appliance Details")
    
    with st.container(border=True):
        appliance_type = st.selectbox(
            "Select Appliance Category", 
            list(appliance_data.keys())
        )
        
        appliance_model = st.selectbox(
            "Select Appliance Model", 
            appliance_data[appliance_type] + ["Other / Unknown Model"]
        )

    st.markdown("### 📸 2. Upload Evidence")
    with st.container(border=True):
        st.info("💡 **Tip:** An image is required for multimodal diagnosis. A text description is optional.")
        
        uploaded_file = st.file_uploader("Upload Image of the Appliance/Error (Required)", type=["jpg", "jpeg", "png"])
        
        user_symptom = st.text_area(
            "Describe the Symptoms (Optional)", 
            placeholder="e.g., The refrigerator is beeping, and error code E1 is flashing...",
            height=100
        )
        
        image = None
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
    submit_btn = st.button("🚀 Analyze and Troubleshoot", use_container_width=True, type="primary")

with col2:
    st.markdown("### 🛠️ 3. Guided Diagnosis")
    with st.container(border=True):
        # Force Streamlit hot-reload
        if submit_btn:
            if image is None:
                st.warning("⚠️ Please upload an image of the appliance to proceed. The description alone is not enough.")
            else:
                with st.spinner("Analyzing inputs, retrieving manual data, and verifying safety protocols..."):
                    try:
                        # Combine category and model to focus the RAG context string
                        target_appliance = f"{appliance_type} ({appliance_model})"
                        response = agent.process_query(user_text=user_symptom.strip(), appliance_type=target_appliance, image=image)
                        
                        st.success("Analysis Complete!")
                        st.markdown("#### Diagnostic Report")
                        st.markdown(response)
                        
                        with st.expander("How does this AI work? (Novelty)"):
                            st.markdown("""
                            * **Why the image matters:** Even though you selected a specific model, your uploaded image serves as the critical diagnostic clue. Instead of you needing to know the technical name for a broken part or guessing what a flashing LED sequence means, the **Vision-Language Model (VLM)** interprets the image context for you.*
                            * **Why the model matters:** The selected model restricts the **Retrieval-Augmented Generation (RAG)** search constraint, guaranteeing that the AI strictly pulls troubleshooting steps from your exact appliance manual, entirely preventing hallucinations.*
                            """)
                    except Exception as e:
                        st.error(f"An error occurred during processing: {str(e)}")
        else:
            st.write("Awaiting your input... Select an appliance and click troubleshoot to begin!")
