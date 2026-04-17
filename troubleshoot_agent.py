import os
import base64
from io import BytesIO
from PIL import Image
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

class TroubleshootingAgent:
    def __init__(self, persist_directory="chroma_db"):
        if not os.environ.get("GOOGLE_API_KEY"):
            raise ValueError("Google API key not found. Set GOOGLE_API_KEY environment variable.")
            
        from langchain_community.embeddings import HuggingFaceEmbeddings
        print("Initializing Embeddings and Vector DB...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        if not os.path.exists(persist_directory):
            print("WARNING: Chroma DB directory not found. The assistant will operate without manual knowledge.")
            self.vector_db = None
        else:
            self.vector_db = Chroma(persist_directory=persist_directory, embedding_function=self.embeddings)
            
        print("Initializing Google Gemini Vision Model...")
        # Using gemini-1.5-flash for speed and multimodal capabilities, suitable for this agent
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", max_output_tokens=1024, temperature=0.1)

    def retrieve_context(self, query, k=4):
        if not self.vector_db:
            return "No official manuals indexed. Operating via general knowledge."
            
        docs = self.vector_db.similarity_search(query, k=k)
        context = "\n\n".join([f"Source Document: {doc.metadata.get('appliance_source', 'Unknown')}\n{doc.page_content}" for doc in docs])
        return context

    def encode_image(self, pil_img):
        # Convert PIL image to base64 string
        buffered = BytesIO()
        pil_img.convert("RGB").save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{img_str}"

    def process_query(self, user_text, appliance_type="Unknown", image=None):
        # Enhance query with appliance type context for better retrieval
        search_query = f"{appliance_type}: {user_text}"
        context = self.retrieve_context(search_query)
        
        sys_prompt = (
            "You are a highly secure and reliable Multimodal Appliance Troubleshooting Assistant.\n"
            "Your main goal is to diagnose appliance issues using provided images and textual descriptions, "
            "while rigidly anchoring your advice in the provided official manual context (Retrieval-Augmented Generation).\n\n"
            "SAFETY REQUIREMENTS:\n"
            "1. Prioritize user safety. Do not recommend dismantling or touching internal electrical parts if not explicitly instructed in the manual.\n"
            "2. Always advise the user to unplug the appliance and turn off power supplies before performing any checks.\n"
            "3. If an issue seems critical (e.g., smoke, sparks, gas leakage) or is missing from the manual context, immediately recommend calling a certified technician.\n"
            "4. NEVER hallucinate diagnostic steps. Base your step-by-step guidance ONLY on the provided Knowledge Base Context. If it's not there, state that clearly.\n"
            "5. **CRITICAL RULE**: You are an automated diagnostic report generator, NOT a chatbot.\n"
            "   - NEVER ask the user questions.\n"
            "   - NEVER ask the user to provide more details.\n"
            "   - If no text description is provided and the image shows no defect, you MUST \n"
            "     exclusively declare that no physical defects were found and diagnosis is aborted.\n"
            "   - Do NOT offer assistance or ask for symptoms.\n\n"
            f"--- KNOWLEDGE BASE CONTEXT (Retrieved from {appliance_type} Manuals) ---\n"
            f"{context}\n"
            "-----------------------------\n"
            "Provide your response in clear, structured markdown."
        )
        
        messages = [SystemMessage(content=sys_prompt)]
        
        # Build user message
        if not user_text.strip():
            fallback_prompt = (
                "Analyze the image. If you see a visible error code or broken part, diagnose it.\n"
                "IF AND ONLY IF there are no visible defects, do NOT ask the user for more details.\n"
                "Instead, clearly state that no visible defects were detected, and then provide \n"
                "a list of GENERAL troubleshooting and routine maintenance tips for this specific \n"
                "appliance model based strictly on the provided manual context."
            )
            user_content = [{"type": "text", "text": fallback_prompt}]
        else:
            user_content = [{"type": "text", "text": f"User's Query / Symptom: {user_text}"}]
        
        if image:
            base64_image = self.encode_image(image)
            user_content.append({
                "type": "image_url", 
                "image_url": {"url": base64_image}
            })
        
        messages.append(HumanMessage(content=user_content))
        
        response = self.llm.invoke(messages)
        return response.content
