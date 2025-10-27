import os
import base64
from openai import OpenAI
from twilio.twiml.voice_response import VoiceResponse, Gather
from typing import Optional

class VoiceEngine:
    def __init__(self):
        self.openai_client = None
        self.use_openai_voice = os.getenv('USE_OPENAI_VOICE', 'false').lower() == 'true'
        self.openai_voice = os.getenv('OPENAI_VOICE', 'alloy')
        self.twilio_voice = os.getenv('AI_VOICE', 'Polly.Joanna-Neural')
        self.language = 'en-US'
        
        if self.use_openai_voice:
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OPENAI_API_KEY required when using OpenAI voice")
            self.openai_client = OpenAI(api_key=api_key)
            print(f"🎵 Using OpenAI TTS with voice: {self.openai_voice}")
        else:
            print(f"🎵 Using Twilio TTS with voice: {self.twilio_voice}")
    
    def text_to_speech(self, text: str, voice: Optional[str] = None) -> bytes:
        """Convert text to speech using OpenAI TTS"""
        if not self.use_openai_voice:
            raise ValueError("OpenAI TTS not enabled")
        
        if voice is None:
            voice = self.openai_voice
        
        try:
            response = self.openai_client.audio.speech.create(
                model="tts-1",
                voice=voice,
                input=text
            )
            return response.content
        except Exception as e:
            print(f"❌ OpenAI TTS error: {e}")
            raise
    
    def create_speech_response(self, text: str, response: VoiceResponse, 
                             allow_interrupt: bool = True, 
                             gather_action: str = '/voice/interrupt') -> None:
        """Create speech response using configured voice provider"""
        if self.use_openai_voice:
            self._add_openai_speech(text, response, allow_interrupt, gather_action)
        else:
            self._add_twilio_speech(text, response, allow_interrupt, gather_action)
    
    def _add_openai_speech(self, text: str, response: VoiceResponse, 
                          allow_interrupt: bool, gather_action: str) -> None:
        """Add speech using OpenAI TTS"""
        try:
            audio_data = self.text_to_speech(text)
            audio_b64 = base64.b64encode(audio_data).decode('utf-8')
            
            if allow_interrupt:
                gather = Gather(
                    input='speech dtmf',
                    action=gather_action,
                    method='POST',
                    timeout=0.5,
                    num_digits=1,
                    barge_in=True,
                    speech_timeout=1
                )
                gather.play(f"data:audio/mp3;base64,{audio_b64}")
                response.append(gather)
            else:
                response.play(f"data:audio/mp3;base64,{audio_b64}")
                
        except Exception as e:
            print(f"❌ OpenAI TTS failed, falling back to Twilio: {e}")
            self._add_twilio_speech(text, response, allow_interrupt, gather_action)
    
    def _add_twilio_speech(self, text: str, response: VoiceResponse, 
                          allow_interrupt: bool, gather_action: str) -> None:
        """Add speech using Twilio TTS"""
        if allow_interrupt:
            gather = Gather(
                input='speech dtmf',
                action=gather_action,
                method='POST',
                timeout=0.5,
                num_digits=1,
                barge_in=True,
                speech_timeout=1,
                language=self.language
            )
            gather.say(text, voice=self.twilio_voice, language=self.language)
            response.append(gather)
        else:
            response.say(text, voice=self.twilio_voice, language=self.language)
    
    def create_gather(self, action: str, method: str = 'POST', 
                     timeout: int = 5, with_speech: bool = True) -> Gather:
        """Create a Gather element with common settings"""
        gather = Gather(
            input='speech dtmf',
            action=action,
            method=method,
            timeout=timeout,
            speech_timeout='auto',
            num_digits=1,
            language=self.language,
            barge_in=True,
            speech_model='phone_call',
            enhanced=True,
            action_on_empty_result=True,
            partial_result_callback='/voice/partial',
            partial_result_callback_method='POST'
        )
        
        if with_speech:
            greeting = "Hello! I'm your AI assistant. What would you like to know?"
            if os.getenv('ENABLE_INTERRUPTION', 'true').lower() == 'true':
                greeting += " You can interrupt me at any time by just starting to speak."
            
            self._add_twilio_speech(greeting, gather, allow_interrupt=False, gather_action='')
        
        return gather