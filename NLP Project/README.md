# PrepAI - AI Interview Platform# 🎯 PrepAI — AI Interview Platform



An intelligent AI-powered interview platform built with **Flask** and **Groq AI (LLaMA 3.3 70B)**. It conducts realistic technical and behavioral interviews with resume-based personalization, real-time NLP analysis, speech recognition, text-to-speech, adaptive difficulty via reinforcement learning, advanced audio processing, and generates detailed performance reports with video summaries.An intelligent AI-powered interview platform built with **Flask** and **Groq AI (LLaMA 3.3 70B)**. It conducts realistic technical and behavioral interviews with resume-based personalization, real-time NLP analysis, speech-to-text / text-to-speech support, and generates detailed performance reports.



## Features## Features



### Core Interview Engine- 🎤 **Realistic Interview Simulation** — AI asks adaptive follow-up questions based on your answers

- AI-Powered Interviews - Realistic mock interviews using Groq LLaMA 3.3 70B model- � **Resume-Based Personalization** — Upload your PDF resume; questions are tailored to your skills and experience

- Resume-Based Personalization - Upload a PDF resume for tailored questions- 👨‍💼👩‍💼 **Interviewer Personalities** — Choose between James (strict, analytical) or Sarah (friendly, encouraging)

- Interviewer Personas - Choose between James (strict, formal) or Sarah (friendly, encouraging)- �📝 **Multiple Interview Types** — Technical, Behavioral, HR, or Mixed interviews

- Interview Types - Technical, Behavioral, or Mixed interview formats- 🎯 **Role-Specific Questions** — Tailored to your job role and experience level

- Performance Reports - Detailed scoring with strengths, improvements, and recommendations- 🧠 **Real-Time NLP Analysis** — Sentiment analysis, filler word detection, keyword extraction, readability scoring, and confidence scoring on every response

- 🎙️ **Speech-to-Text** — Record your answers via microphone (Groq Whisper API)

### Reinforcement Learning (Adaptive Difficulty)- � **Text-to-Speech** — AI interviewer reads questions aloud (Browser Web Speech API)

- Q-Learning Agent - Dynamically adjusts interview difficulty based on candidate performance- �📊 **Performance Report** — Detailed scoring, category breakdown, strengths, improvements, and hire recommendation

- 4 Difficulty Levels - Easy, Medium, Hard, Expert with smooth transitions- 💬 **Conversational UI** — 8-page single-page application with chat interface, transcript sidebar, and NLP insights panel

- Reward-Based Adaptation - Evaluates confidence, sentiment, filler usage, and readability- 🌐 **Web-Based** — Accessible via browser at `localhost:5000`

- Epsilon-Greedy Exploration - Balances exploitation of known strategies with exploration

- Real-Time RL Dashboard - Shows current difficulty, Q-values, reward history, and episode count## Quick Start



### Speech and Audio Features### 1. Create a virtual environment (recommended)

- Automatic Speech Recognition (ASR) - Groq Whisper (whisper-large-v3) for accurate speech-to-text```bash

- Text-to-Speech (Client) - Browser Web Speech API for instant voice playbackpython -m venv .venv

- Text-to-Speech (Server) - Microsoft Edge Neural Voices via edge-tts for high-quality speech.venv\Scripts\activate        # Windows

- Text-to-Audio - Generate audio files from text with optional effects (speed, pitch adjustments)# source .venv/bin/activate   # macOS/Linux

- Audio-to-Audio - Noise reduction, normalization, and audio enhancement processing```

- Audio Classification - Analyze audio for speech rate, energy levels, pitch, and speaking patterns

- Voice Activity Detection (VAD) - Detect speech segments in audio with energy-based analysis### 2. Install dependencies

```bash

### NLP Analysispip install -r requirements.txt

- Sentiment Analysis - Real-time sentiment tracking of candidate responsespython -m spacy download en_core_web_sm

- Keyword Extraction - Identifies key technical terms and conceptspython -m textblob.download_corpora

- Filler Word Detection - Tracks usage of filler words like um, uh, like, etc.```

- Readability Scoring - Evaluates response clarity and complexity

- Confidence Scoring - Composite metric combining all NLP signals### 3. Run the app

```bash

### Video Generationpython app.py

- Image-Text-to-Video - Generates interview summary videos from performance reports```

- Visual Charts - Includes performance score charts and category breakdownsThe server starts at **http://localhost:5000**

- Multi-Frame Composition - Title, scores, charts, strengths, improvements, and recommendations

- MP4 Export - Download generated summary videos directly## Project Structure



## Tech Stack```

NLP Project/

| Layer | Technology |├── app.py                  # Flask backend — API routes, Groq AI integration

|-------|-----------|├── nlp_middleware.py        # NLP analysis engine (spaCy + TextBlob)

| Backend | Flask 3.0+ (Python) |├── resume_parser.py         # PDF resume text extraction (pypdf)

| AI Model | Groq API - LLaMA 3.3 70B Versatile |├── templates/

| Speech-to-Text | Groq Whisper - whisper-large-v3 |│   └── index.html           # Full SPA frontend (1,597 lines)

| Text-to-Speech | edge-tts (Microsoft Edge Neural Voices) |├── uploads/                 # Temporary resume upload directory

| NLP | spaCy (en_core_web_sm) + TextBlob |├── requirements.txt         # Python dependencies

| Reinforcement Learning | Custom Q-Learning Agent (NumPy) |└── README.md

| Audio Processing | SciPy + NumPy (classification, VAD, noise reduction) |```

| Video Generation | Pillow + MoviePy + Matplotlib |

| PDF Parsing | pypdf |## Tech Stack

| Frontend | HTML/CSS/JS + Tailwind CSS + Material Icons |

- **Backend**: Flask 3.0+

## Project Structure- **AI Model**: Groq API — LLaMA 3.3 70B Versatile (chat), Whisper Large V3 (STT)

- **NLP**: spaCy (`en_core_web_sm`) + TextBlob — sentiment, entities, fillers, readability, confidence

```- **Resume Parsing**: pypdf

NLP Project/- **TTS**: Browser Web Speech API (client-side, zero cost)

├── app.py                    # Flask server with all API routes- **Frontend**: Tailwind CSS + Material Icons (CDN), vanilla JavaScript

├── nlp_middleware.py          # NLP analysis engine (sentiment, keywords, fillers)- **Language**: Python 3.10+

├── resume_parser.py           # PDF resume text extraction

├── reinforcement_learning.py  # Q-learning adaptive difficulty agent## NLP Middleware

├── audio_processor.py         # TTS, audio classification, VAD, audio-to-audio

├── video_generator.py         # Interview summary video generationEvery candidate response is analyzed in real-time with the following NLP operations:

├── templates/

│   └── index.html             # Single-page frontend application| Analysis | Library | Output |

├── requirements.txt           # Python dependencies|----------|---------|--------|

└── README.md| Sentiment Analysis | TextBlob | Polarity, subjectivity, positive/negative/neutral label |

```| Keyword Extraction | spaCy | Named entities (NER), noun chunks, tech terms |

| Filler Word Detection | Custom | 30+ filler words/phrases with count and percentage |

## API Endpoints| Readability Scoring | spaCy | Avg sentence length, vocabulary richness, grade level |

| Confidence Score | Composite | 0–100 score combining all metrics |

| Method | Endpoint | Description |

|--------|----------|-------------|## How It Works

| GET | `/` | Serve the SPA frontend |

| POST | `/api/upload-resume` | Upload PDF resume for parsing |1. **Sign up / Log in** on the landing page

| POST | `/api/start` | Start interview session (initializes RL agent) |2. **Upload your resume** (optional PDF) — questions will be personalized

| POST | `/api/chat` | Send message and get AI response (with RL update) |3. **Select interviewer** — James (male, strict) or Sarah (female, friendly)

| POST | `/api/speech-to-text` | Transcribe audio via Groq Whisper |4. **Configure interview** — name, role, experience, type, number of questions

| POST | `/api/analyze-nlp` | Standalone NLP analysis |5. **Chat with the AI interviewer** — type or use the 🎙️ microphone

| POST | `/api/tts` | Server-side text-to-speech (edge-tts) |6. **View NLP insights** in real-time (sentiment, fillers, confidence)

| POST | `/api/text-to-audio` | Generate audio file from text |7. **Receive a performance report** with scores, strengths, and improvements

| POST | `/api/classify-audio` | Classify audio features (rate, energy, pitch) |8. **Download** report (JSON) and transcript (TXT)

| POST | `/api/vad` | Voice activity detection on audio |

| POST | `/api/audio-to-audio` | Audio processing (noise reduction, enhance) |## API Endpoints

| POST | `/api/generate-video` | Generate interview summary video |

| Method | Endpoint | Description |

## NLP Middleware|--------|----------|-------------|

| `GET` | `/` | Serve the SPA frontend |

Every candidate response is analyzed in real-time with the following NLP operations:| `POST` | `/api/upload-resume` | Upload and parse PDF resume |

| `POST` | `/api/start` | Start a new interview session |

| Analysis | Library | Output || `POST` | `/api/chat` | Send message and get AI response + NLP analysis |

|----------|---------|--------|| `POST` | `/api/speech-to-text` | Transcribe audio via Groq Whisper |

| Sentiment Analysis | TextBlob | Polarity, subjectivity, positive/negative/neutral label || `POST` | `/api/analyze-nlp` | Standalone NLP analysis endpoint |

| Keyword Extraction | spaCy | Named entities (NER), noun chunks, tech terms |

| Filler Word Detection | Custom | 30+ filler words/phrases with count and percentage |## License

| Readability Scoring | spaCy | Avg sentence length, vocabulary richness, grade level |MIT

| Confidence Score | Composite | 0-100 score combining all metrics |

## Reinforcement Learning Engine

The Q-learning agent adapts interview difficulty in real-time:

- **States**: easy, medium, hard, expert
- **Actions**: increase_difficulty, maintain, decrease_difficulty
- **Reward Function**: Based on confidence score, sentiment polarity, filler word penalty, and readability
- **Parameters**: Learning rate (alpha=0.1), discount factor (gamma=0.9), exploration rate (epsilon=0.15 with decay)
- **Update Cycle**: After each candidate response, the RL agent evaluates performance and adjusts difficulty

## Audio Processing Pipeline

| Feature | Method | Description |
|---------|--------|-------------|
| Server TTS | edge-tts | High-quality neural voice synthesis (Guy/Jenny voices) |
| Text-to-Audio | edge-tts + effects | Generate audio files with speed/pitch modifications |
| Audio Classification | SciPy | Analyze speech rate, energy, pitch, and classify speaking patterns |
| VAD | Energy-based | Detect speech vs silence segments using frame-level energy thresholds |
| Audio-to-Audio | SciPy + NumPy | Noise reduction, normalization, and enhancement |

## Setup and Installation

### 1. Clone and navigate
```bash
cd "NLP Project"
```

### 2. Create virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m textblob.download_corpora
```

### 4. Run the application
```bash
python app.py
```

The app will be available at **http://localhost:5000**

## How It Works

1. **Upload Resume** (optional) - Upload a PDF for personalized interview questions
2. **Configure Interview** - Select interviewer (James/Sarah), interview type, and job role
3. **Start Interview** - The RL agent initializes at medium difficulty
4. **Answer Questions** - Type or use voice input; NLP analyzes each response in real-time
5. **Adaptive Difficulty** - The Q-learning agent adjusts question difficulty based on your performance
6. **Audio Analysis** - Voice responses are classified for speech patterns and quality
7. **End Interview** - Receive a detailed performance report with scores and recommendations
8. **Generate Video** - Create an MP4 summary video of your interview performance

## License

This project is developed as a **Semester 6 NLP Assignment**.
