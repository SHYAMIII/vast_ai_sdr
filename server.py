from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import Response, PlainTextResponse, JSONResponse
from typing import Optional, Dict, List
import uvicorn
import os
import json
import time
from rag_system import RAGSystem
from voice_engine import VoiceEngine

class ConversationManager:
    """Manage conversation history for each call"""
    def __init__(self):
        self.conversations: Dict[str, List[Dict]] = {}
    
    def add_message(self, call_sid: str, role: str, content: str):
        """Add message to conversation history"""
        if call_sid not in self.conversations:
            self.conversations[call_sid] = []
        
        self.conversations[call_sid].append({
            "role": role,
            "content": content,
            "timestamp": time.time()
        })
        
        # Keep only last 10 messages to prevent memory issues
        if len(self.conversations[call_sid]) > 10:
            self.conversations[call_sid] = self.conversations[call_sid][-8:]
    
    def get_history(self, call_sid: str) -> List[Dict]:
        """Get conversation history for call"""
        return self.conversations.get(call_sid, [])
    
    def end_conversation(self, call_sid: str):
        """Clean up conversation history when call ends"""
        if call_sid in self.conversations:
            del self.conversations[call_sid]

class TwilioRAGServer:
    def __init__(self):
        self.app = FastAPI(title="Twilio RAG Voice System with Custom Prompts")
        self.rag_system = None
        self.voice_engine = None
        self.conversation_manager = ConversationManager()
        self._setup()
    
    def _setup(self):
        """Setup server components"""
        # Initialize RAG system
        try:
            self.rag_system = RAGSystem(
                chroma_path=os.getenv('CHROMA_PATH', './chroma_db'),
                model_name=os.getenv('OLLAMA_MODEL', 'mistral:7b-instruct')
            )
            print(f"✅ RAG system initialized: {self.rag_system.get_stats()['chunks']} chunks")
            print(f"🔧 System prompt: {self.rag_system.system_prompt[:100]}...")
        except Exception as e:
            print(f"❌ Failed to initialize RAG system: {e}")
            raise
        
        # Initialize voice engine
        try:
            self.voice_engine = VoiceEngine()
            print("✅ Voice engine initialized")
        except Exception as e:
            print(f"❌ Failed to initialize voice engine: {e}")
            raise
        
        self._setup_routes()
    
    def _setup_routes(self):
        """Setup FastAPI routes with enhanced conversation handling"""
        
        @self.app.get("/")
        async def root():
            return {
                "status": "running",
                "voice_provider": "openai" if self.voice_engine.use_openai_voice else "twilio",
                "rag_chunks": self.rag_system.get_stats()['chunks'],
                "system_prompt": self.rag_system.system_prompt[:100] + "...",
                "endpoints": {
                    "incoming": "/voice/incoming",
                    "make_call": "/make-call",
                    "health": "/health",
                    "update_prompt": "/update-prompt",
                    "docs": "/docs"
                }
            }
        
        @self.app.post("/voice/incoming")
        @self.app.get("/voice/incoming")
        async def incoming_call(request: Request):
            """Handle incoming calls"""
            form_data = await request.form()
            call_sid = form_data.get('CallSid', 'N/A')
            print(f"📞 Incoming call: {call_sid}")
            
            # Initialize conversation
            self.conversation_manager.add_message(
                call_sid, 
                "system", 
                f"Call started. System prompt: {self.rag_system.system_prompt}"
            )
            
            response = VoiceResponse()
            gather = self.voice_engine.create_gather('/voice/process')
            response.append(gather)
            
            # Fallback if no input
            self.voice_engine.create_speech_response(
                "I didn't hear anything. Let me try again.", 
                response, 
                allow_interrupt=False
            )
            response.redirect('/voice/incoming')
            
            return Response(content=str(response), media_type="text/xml")
        
        @self.app.post("/voice/partial")
        async def partial_result(request: Request):
            """Handle partial speech results"""
            form_data = await request.form()
            call_sid = form_data.get('CallSid', 'N/A')
            partial_text = form_data.get('UnstableSpeechResult', '')
            stable_text = form_data.get('SpeechResult', '')
            
            if partial_text:
                print(f"🎙️ [{call_sid}] Partial: {partial_text}")
            if stable_text:
                print(f"✅ [{call_sid}] Stable: {stable_text}")
            
            return Response(content='<?xml version="1.0" encoding="UTF-8"?><Response></Response>', media_type="text/xml")
        
        @self.app.post("/voice/process")
        async def process_speech(
            SpeechResult: Optional[str] = Form(None),
            CallSid: Optional[str] = Form(None),
            Confidence: Optional[str] = Form(None),
            Digits: Optional[str] = Form(None)
        ):
            """Process speech and return answer with conversation history"""
            print(f"🎤 [{CallSid}] Question: '{SpeechResult}' | Digits: {Digits} | Confidence: {Confidence}")
            
            response = VoiceResponse()
            
            # Check for interruption
            if Digits:
                print(f"⚡ [{CallSid}] User interrupted with digit: {Digits}")
                self.voice_engine.create_speech_response(
                    "I see you want to interrupt. What's your question?", 
                    response
                )
                response.redirect('/voice/incoming')
                return Response(content=str(response), media_type="text/xml")
            
            if SpeechResult:
                # Add user message to conversation history
                self.conversation_manager.add_message(CallSid, "user", SpeechResult)
                
                # Get conversation history
                history = self.conversation_manager.get_history(CallSid)
                
                # Query RAG system with conversation history
                answer = self.rag_system.query(SpeechResult, conversation_history=history)
                print(f"💡 [{CallSid}] Answer: {answer[:100]}...")
                
                # Add assistant response to conversation history
                self.conversation_manager.add_message(CallSid, "assistant", answer)
                
                # Speak the answer with interruption support
                self.voice_engine.create_speech_response(answer, response, allow_interrupt=True)
                
                response.pause(length=1)
                
                # Follow-up question
                gather = self.voice_engine.create_gather('/voice/process')
                followup = "Anything else? Just start speaking to ask another question"
                if os.getenv('ENABLE_INTERRUPTION', 'true').lower() == 'true':
                    followup += ", or press any key to interrupt."
                
                self.voice_engine._add_twilio_speech(followup, gather, allow_interrupt=False, gather_action='')
                response.append(gather)
                
                # End call if no response
                self.voice_engine.create_speech_response(
                    "Thank you for using our AI assistant. Have a great day!", 
                    response, 
                    allow_interrupt=False
                )
                response.hangup()
            else:
                print(f"⚠️ [{CallSid}] No speech detected")
                self.voice_engine.create_speech_response(
                    "I'm sorry, I didn't quite catch that. Let me try again.", 
                    response
                )
                response.redirect('/voice/incoming')
            
            return Response(content=str(response), media_type="text/xml")
        
        @self.app.post("/voice/interrupt")
        async def handle_interrupt(
            SpeechResult: Optional[str] = Form(None),
            CallSid: Optional[str] = Form(None),
            Digits: Optional[str] = Form(None)
        ):
            """Handle interruption during AI speech"""
            print(f"⚡ [{CallSid}] INTERRUPTION DETECTED! Speech: '{SpeechResult}' | Digits: {Digits}")
            
            response = VoiceResponse()
            
            if SpeechResult:
                print(f"🎤 [{CallSid}] Processing interruption: {SpeechResult}")
                
                # Add user interruption to conversation history
                self.conversation_manager.add_message(CallSid, "user", SpeechResult)
                history = self.conversation_manager.get_history(CallSid)
                
                answer = self.rag_system.query(SpeechResult, conversation_history=history)
                self.conversation_manager.add_message(CallSid, "assistant", answer)
                
                self.voice_engine.create_speech_response("Got it. " + answer, response)
            elif Digits:
                print(f"⚡ [{CallSid}] Digit interrupt: {Digits}")
                self.voice_engine.create_speech_response(
                    "Yes, I'm listening. What's your question?", 
                    response
                )
            
            response.redirect('/voice/process')
            return Response(content=str(response), media_type="text/xml")
        
        @self.app.post("/voice/status")
        async def call_status(request: Request):
            """Handle call status and clean up ended conversations"""
            form_data = await request.form()
            call_sid = form_data.get('CallSid')
            status = form_data.get('CallStatus')
            
            print(f"📊 Call {call_sid}: {status}")
            
            # Clean up completed conversations
            if status in ['completed', 'failed', 'busy', 'no-answer']:
                self.conversation_manager.end_conversation(call_sid)
                print(f"🧹 Cleared conversation history for {call_sid}")
            
            return PlainTextResponse("OK")
        
        @self.app.post("/update-prompt")
        async def update_system_prompt(request: Request):
            """Update the system prompt dynamically"""
            try:
                data = await request.json()
                new_prompt = data.get('prompt')
                
                if not new_prompt:
                    return JSONResponse(
                        status_code=400, 
                        content={'error': 'Prompt is required'}
                    )
                
                self.rag_system.update_system_prompt(new_prompt)
                
                return {
                    'success': True,
                    'message': 'System prompt updated',
                    'new_prompt_preview': new_prompt[:100] + "..." if len(new_prompt) > 100 else new_prompt
                }
                
            except Exception as e:
                return JSONResponse(
                    status_code=500,
                    content={'error': f'Failed to update prompt: {str(e)}'}
                )
        
        @self.app.get("/config")
        async def get_config():
            """Get current system configuration"""
            return {
                'system_prompt': self.rag_system.system_prompt,
                'rag_config': self.rag_system.get_config(),
                'voice_provider': 'openai' if self.voice_engine.use_openai_voice else 'twilio'
            }
        
        @self.app.get("/health")
        async def health():
            """Health check endpoint"""
            import ollama
            
            ollama_ok = True
            try:
                ollama.list()
            except:
                ollama_ok = False
            
            return {
                'status': 'healthy',
                'rag_system': self.rag_system.get_stats(),
                'config': self.rag_system.get_config(),
                'voice_engine': {
                    'provider': 'openai' if self.voice_engine.use_openai_voice else 'twilio',
                    'status': 'healthy'
                },
                'ollama': ollama_ok,
                'active_conversations': len(self.conversation_manager.conversations)
            }
    
    def start(self, host: str = "0.0.0.0", port: int = 5000):
        """Start the server"""
        print(f"\n🚀 Starting Twilio RAG Server with Custom Prompts")
        print(f"📡 Server: http://{host}:{port}")
        print(f"📖 API Docs: http://{host}:{port}/docs")
        print(f"💚 Health: http://{host}:{port}/health")
        print(f"🎵 Voice Provider: {'OpenAI' if self.voice_engine.use_openai_voice else 'Twilio'}")
        print(f"🔧 System Prompt: {self.rag_system.system_prompt[:100]}...")
        
        uvicorn.run(self.app, host=host, port=port, log_level="info")