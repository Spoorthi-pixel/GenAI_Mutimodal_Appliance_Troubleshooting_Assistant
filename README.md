# Multimodal Appliance Troubleshooting Assistant

## Overview
The **Multimodal Appliance Troubleshooting Assistant** is a GenAI-powered diagnostic tool designed to address the challenges users face when repairing household appliances. By combining **Vision-Language Models (VLMs)** such as Gemini with **Retrieval-Augmented Generation (RAG)**, this application accurately diagnoses issues from images, identifies error codes automatically, and strictly provides guided repairs grounded in official owner's manuals.

Developed for the `UE23CS342BA4 : Generative AI and Its Applications` course.

## Key Features & Novelty
- **Multimodal Defect Detection:** Bypasses user-described symptoms by extracting error codes (e.g., "5Ud") or physical damages directly from appliance images.
- **Safety-First Agentic RAG:** To mitigate LLM hallucinations and dangerous repair advice, the system intercepts generic API generations and rigidly enforces output sourced *only* from the vector databases. If an issue is absent from a manual, a safety protocol is triggered advising the user to contact a certified technician.
- **Automated Fallback Architecture:** Deep Python integrations prevent the AI model from acting as a conversational chatbot, forcefully redirecting missing symptoms to general troubleshooting documentation without prompting the user.

## System Architecture
1. **Manual Ingestion (`ingest_manuals.py`):** Parses raw PDF appliance manuals and converts them into dense embeddings (`all-MiniLM-L6-v2`) inside a local `chroma_db` vector database. 
2. **Automated Vision Classifier (`analyze_images.py`):** A bulk-renaming Python automation script. Uses the Gemini multimodal vision model to read dozens of messy appliance images, dynamically classifying the manufacturer and model, and renaming the `.jpeg` inputs accurately. Includes intelligent API quota-limit backoffs.
3. **Agent Pipeline (`troubleshoot_agent.py`):** The core reasoning loop coordinating between user input, image semantics, RAG similarity search, and rigid anti-hallucination overrides.
4. **Streamlit UI (`app.py`):** The front-end application allowing straightforward drag-and-drop analysis.

## Setup & Installation
1. **Clone the repository:**
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Set Up API Credentials:**
   Create a `.env` file in the root directory and add a fresh Google Gemini API Key:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Usage

> [!IMPORTANT]
> The `/manuals` and `/images` directories are **not included** in this repository due to their large size. You must manually create these folders and populate them with your appliance documentation and test images before running the scripts.

**Step 1: Prep the RAG Database**
Create a `manuals/` directory and add your PDF appliance manuals. Then, run the ingestion script to parse and embed them.
```bash
mkdir -p manuals
# Add your PDF manuals to manuals/
python3 ingest_manuals.py
```

**Step 2: Automate Image Annotations**
Create an `images/` directory and add your appliance photos. Run this script to categorize them using AI.
```bash
mkdir -p images
# Add your appliance images to images/
python3 analyze_images.py
```

**Step 3: Launch the UI**
```bash
streamlit run app.py
```

## Contributors
* Spoorthi S H (PES2UG23CS593)
* Sukrutha D (PES2UG23CS622)
* T G Sanjana (PES2UG23CS638)
