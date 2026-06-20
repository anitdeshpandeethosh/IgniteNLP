import asyncio
import google.generativeai as genai
import json
from app.models.document import DocumentChunk
from app.core.config import get_settings

class ChiefAuditor:
    def __init__(self):
        settings = get_settings()
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel('gemini-2.5-flash')

    async def run_audit(self, chunks: list[DocumentChunk], qdrant_client):
        context_text = "\n".join([c.text for c in chunks[:50]])
        
        # RAG Retrieval: Search for guidelines relevant to the protocol text
        guidelines = qdrant_client.search_guidelines(context_text, limit=5)
        
        prompt = f"""
        You are an expert Medical Device Regulatory Auditor.
        Review the following excerpts from a clinical study protocol and compare it against the retrieved guidelines.
        Identify any planted violation statements that contradict the guidelines (missing requirements, incorrect procedures, etc).
        
        Retrieved Regulatory Guidelines (RAG Context):
        {guidelines}

        Protocol Excerpts:
        {context_text}
        
        Return ONLY a JSON object with this exact structure (no markdown formatting, no backticks):
        {{
            "compliance_score": 85,
            "findings": [
                {{
                    "severity": "Low" | "Medium" | "High" | "Critical",
                    "article": "The relevant guideline or clause",
                    "section": "Document section name",
                    "evidence": "The potentially violating statement from the protocol",
                    "reasoning": "A short explanation of the issue",
                    "confidence": 0.95,
                    "suggested_correction": "A suggested correction to fix the protocol"
                }}
            ],
            "coverage": {{
                "Guidelines": "Reviewed"
            }}
        }}
        """
        
        try:
            loop = asyncio.get_event_loop()
            
            # Force strict JSON output
            config = genai.GenerationConfig(response_mime_type="application/json")
            
            response = await loop.run_in_executor(
                None, 
                lambda: self.model.generate_content(prompt, generation_config=config)
            )
            response_text = response.text.strip()
            return json.loads(response_text)
            
        except Exception as e:
            print(f"Error calling Gemini: {e}")
            return {
                "compliance_score": 0,
                "findings": [
                    {
                        "severity": "CRITICAL",
                        "article": "System Error",
                        "section": "API Integration",
                        "evidence": str(e),
                        "reasoning": "Failed to connect to the Gemini API or LLM parsing error.",
                        "confidence": 0.0,
                        "suggested_correction": "Check backend logs."
                    }
                ],
                "coverage": {}
            }
