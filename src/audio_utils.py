"""
Audio utilities for speech-to-text and text-to-speech
"""
import os
import io
import tempfile
from typing import Optional

try:
    import speech_recognition as sr
    SPEECH_RECOGNITION_AVAILABLE = True
except ImportError:
    SPEECH_RECOGNITION_AVAILABLE = False
    print("⚠️  speech_recognition not installed. Run: pip install SpeechRecognition")

try:
    from gtts import gTTS
    from pydub import AudioSegment
    from pydub.playback import play
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False
    print("⚠️  gTTS/pydub not installed. Run: pip install gtts pydub")

class AudioProcessor:
    def __init__(self, language: str = "en-US"):
        self.language = language
        self.recognizer = None
        
        if SPEECH_RECOGNITION_AVAILABLE:
            self.recognizer = sr.Recognizer()
    
    def speech_to_text(self, audio_data: Optional[bytes] = None, 
                      audio_file: Optional[str] = None) -> str:
        """
        Convert speech to text
        
        Args:
            audio_data: Raw audio bytes (WAV format)
            audio_file: Path to audio file
            
        Returns:
            Transcribed text or error message
        """
        if not SPEECH_RECOGNITION_AVAILABLE:
            return "Speech recognition not available. Please install SpeechRecognition."
        
        try:
            if audio_data:
                # Create temporary file from bytes
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio_data)
                    tmp_path = tmp.name
                
                # Use the file
                with sr.AudioFile(tmp_path) as source:
                    audio = self.recognizer.record(source)
                    text = self.recognizer.recognize_google(audio, language=self.language)
                
                # Clean up
                os.unlink(tmp_path)
                
            elif audio_file and os.path.exists(audio_file):
                with sr.AudioFile(audio_file) as source:
                    audio = self.recognizer.record(source)
                    text = self.recognizer.recognize_google(audio, language=self.language)
            
            else:
                # Use microphone
                print("🎤 Listening... Speak now")
                with sr.Microphone() as source:
                    self.recognizer.adjust_for_ambient_noise(source)
                    audio = self.recognizer.listen(source, timeout=5)
                    text = self.recognizer.recognize_google(audio, language=self.language)
            
            return text
            
        except sr.UnknownValueError:
            return "Could not understand audio"
        except sr.RequestError as e:
            return f"Speech recognition service error: {e}"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def text_to_speech(self, text: str, 
                      language: str = "en",
                      slow: bool = False) -> Optional[bytes]:
        """
        Convert text to speech
        
        Args:
            text: Text to convert
            language: Language code
            slow: Speak slowly
            
        Returns:
            Audio bytes (MP3 format) or None
        """
        if not GTTS_AVAILABLE:
            print("Text-to-speech not available")
            return None
        
        try:
            # Create gTTS object
            tts = gTTS(text=text, lang=language, slow=slow)
            
            # Save to bytes buffer
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            
            return audio_buffer.read()
            
        except Exception as e:
            print(f"Error generating speech: {e}")
            return None
    
    def save_audio_file(self, audio_bytes: bytes, filename: str = "output.mp3"):
        """Save audio bytes to file"""
        try:
            with open(filename, "wb") as f:
                f.write(audio_bytes)
            print(f"💾 Audio saved to {filename}")
            return True
        except Exception as e:
            print(f"Error saving audio: {e}")
            return False
    
    def play_audio(self, audio_bytes: bytes):
        """Play audio bytes"""
        if not GTTS_AVAILABLE:
            print("Cannot play audio - pydub not installed")
            return
        
        try:
            # Convert bytes to AudioSegment
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="mp3")
            play(audio)
        except Exception as e:
            print(f"Error playing audio: {e}")

# Singleton instance
_audio_processor = None

def get_audio_processor():
    global _audio_processor
    if _audio_processor is None:
        _audio_processor = AudioProcessor()
    return _audio_processor