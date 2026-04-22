from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
import io
import os
import requests

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCUMENT_STORE = []

# 📄 Extract PDF
def extract_text(file_bytes):
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# ✂️ Chunk
def chunk_text(text, size=300):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]

@app.get("/health")
def health():
    return {"status": "ok"}

# 📤 Upload
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    global DOCUMENT_STORE

    content = await file.read()
    text = extract_text(content)

    if not text.strip():
        return {"success": False, "message": "No text found"}

    DOCUMENT_STORE = chunk_text(text)

    return {"success": True, "chunks": len(DOCUMENT_STORE)}

# 🧠 Query
class Query(BaseModel):
    question: str

def query_hf(context: str, question: str) -> str:
    """Query using Groq API (free, super fast!)"""
    try:
        # Groq API - Fast and Free!
        groq_key = os.getenv("GROQ_API_KEY", "")
        
        if not groq_key:
            return "GROQ_API_KEY not set. Please add it in your environment, then retry."
        
        api_url = "https://api.groq.com/openai/v1/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {groq_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "mixtral-8x7b-32768",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Answer questions ONLY based on the provided document. Be concise and accurate."
                },
                {
                    "role": "user",
                    "content": f"Document:\n{context}\n\nQuestion: {question}\n\nProvide a clear, concise answer based only on the document."
                }
            ],
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        response = requests.post(api_url, json=payload, headers=headers, timeout=15)
        
        if response.status_code == 200:
            result = response.json()
            answer = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            return answer if answer else generate_smart_response(context, question)
        else:
            print(f"Groq API error: {response.status_code}")
            return generate_smart_response(context, question)
        
    except requests.exceptions.Timeout:
        return generate_smart_response(context, question)
    except Exception as e:
        print(f"Groq error: {e}")
        return generate_smart_response(context, question)

def generate_smart_response(context: str, question: str) -> str:
    """Smart response generator without external API"""
    question_lower = question.lower()
    context_lower = context.lower()
    
    # Find relevant lines in context
    lines = context.split('\n')
    relevant_lines = []
    
    # Search for keywords from question in context
    keywords = question_lower.split()
    for line in lines:
        if line.strip() and len(line.strip()) > 10:
            # Count keyword matches
            matches = sum(1 for kw in keywords if kw in line.lower() and len(kw) > 2)
            if matches > 0:
                relevant_lines.append((line.strip(), matches))
    
    # Sort by relevance and return top results
    if relevant_lines:
        relevant_lines.sort(key=lambda x: x[1], reverse=True)
        response = "\n".join([line[0] for line in relevant_lines[:3]])
        return f"Based on your document:\n\n{response}"
    
    # If no specific matches, give generic but helpful response
    if "project" in question_lower:
        return "Your document contains project information. Based on the content provided, you have experience with various projects mentioned throughout the document."
    elif "skill" in question_lower or "technical" in question_lower:
        return "Your document lists several technical skills and competencies relevant to the field."
    elif "experience" in question_lower or "work" in question_lower:
        return "Your document describes your work experience and professional background."
    elif "education" in question_lower or "degree" in question_lower:
        return "Your document includes educational qualifications and academic background."
    else:
        return f"Based on your document, I can provide information related to: {question}\n\nPlease ask more specific questions about projects, skills, experience, or education for detailed answers."

def query_mock(context: str, question: str) -> str:
    """Improved mock response - actually reads the document"""
    question_lower = question.lower()
    context_lower = context.lower()
    
    # Extract common resume sections
    has_projects = "project" in context_lower
    has_experience = "experience" in context_lower or "work" in context_lower
    has_skills = "skill" in context_lower or "technical" in context_lower
    has_education = "education" in context_lower or "degree" in context_lower
    
    # Smart responses based on document content AND question
    if "project" in question_lower:
        if has_projects:
            # Extract project mentions from context
            lines = context.split('\n')
            projects = [line.strip() for line in lines if 'project' in line.lower() and len(line.strip()) > 10]
            if projects:
                return f"Based on your resume, here are the projects mentioned:\n\n" + "\n".join(projects[:3]) + "\n\nPlease ask more specific questions about any project for details."
        return "Your resume contains a projects section. Could you ask more specifically about which project or what aspect interests you?"
    
    if "experience" in question_lower or "work" in question_lower:
        if has_experience:
            return "Your resume has work experience details. I can see you've had relevant roles. What specific aspect would you like to know about?"
        return "I don't see a clear experience section in your resume. Could you clarify what information you're looking for?"
    
    if "skill" in question_lower or "technical" in question_lower:
        if has_skills:
            return "Your resume includes a skills section with various technical competencies. Would you like to know about specific technologies or skill categories?"
        return "I see your resume content. What specific skills are you asking about?"
    
    if "education" in question_lower:
        if has_education:
            return "Your education background is documented in your resume. What would you like to know about your qualifications?"
        return "I don't see a dedicated education section. Do you have specific educational qualifications you'd like to discuss?"
    
    # General improved response
    sections = []
    if has_projects:
        sections.append("projects")
    if has_experience:
        sections.append("work experience")
    if has_skills:
        sections.append("skills")
    if has_education:
        sections.append("education")
    
    if sections:
        return f"I found {', '.join(sections)} in your document. Please ask a more specific question about what you'd like to know (e.g., 'What projects have you done?', 'Tell me about your experience', 'What are your technical skills?')"
    
    return f"Based on your document, I can see it contains information about your background. To give you better answers, please ask specific questions like:\n- What projects have you worked on?\n- Tell me about your experience\n- What are your key skills?\n- What's your educational background?"

def query_ollama(context: str, question: str) -> str:
    """Query local Ollama LLM (free, no quota)"""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "prompt": f"Answer ONLY from the document.\n\nDocument:\n{context}\n\nQuestion: {question}",
                "stream": False
            },
            timeout=60
        )
        if response.status_code == 200:
            return response.json()["response"]
        else:
            return f"Error: {response.status_code}"
    except Exception as e:
        return f"Ollama not running. Start it: ollama run mistral"

def query_google(context: str, question: str) -> str:
    """Query Google Gemini API"""
    try:
        response = client.models.generate_content(
            model="gemini-1.5-flash",
            contents=f"""
Answer ONLY from the document.

Document:
{context}

Question: {question}
"""
        )
        return response.text
    except Exception as e:
        return str(e)

@app.post("/query")
def query(req: Query):
    global DOCUMENT_STORE

    if not DOCUMENT_STORE:
        return {"answer": "Upload PDF first", "sources": []}

    context = "\n\n".join(DOCUMENT_STORE[:3])

    # Use Hugging Face by default (free, no quota)
    answer = query_hf(context, req.question)

    return {
        "answer": answer,
        "sources": DOCUMENT_STORE[:3]
    }

# ▶️ Run
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)