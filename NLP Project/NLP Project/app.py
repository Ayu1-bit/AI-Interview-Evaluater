import json
import os
import sys
import tempfile
import logging

# CRITICAL: Redirect stderr to stdout BEFORE any imports.
# PowerShell treats ANY stderr output as a fatal error and kills the process.
# Flask/werkzeug writes "WARNING: This is a development server..." to stderr.
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass
    sys.stderr = sys.stdout

from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, session
from authlib.integrations.flask_client import OAuth
from openai import OpenAI
from resume_parser import extract_resume_text
from nlp_middleware import analyze_response
from reinforcement_learning import AdaptiveInterviewer
from audio_processor import (
    text_to_speech, text_to_audio_file, preprocess_audio_for_asr,
    transform_audio, classify_audio, detect_voice_activity,
)
from video_generator import generate_interview_video

# Suppress Flask/Werkzeug stderr warnings that crash PowerShell
logging.getLogger("werkzeug").setLevel(logging.ERROR)
cli = sys.modules.get("flask.cli")
if cli:
    cli.show_server_banner = lambda *args, **kwargs: None  # type: ignore[attr-defined]

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "prepai-dev-secret-key-change-in-production")

# ─── OAuth Configuration (Google & GitHub) ──────────────────────────────────────
oauth = OAuth(app)

# Google OAuth — register at https://console.cloud.google.com/apis/credentials
# Set redirect URI to: http://localhost:5000/auth/google/callback
google = oauth.register(
    name="google",
    client_id=os.environ.get("GOOGLE_CLIENT_ID", ""),
    client_secret=os.environ.get("GOOGLE_CLIENT_SECRET", ""),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)

# GitHub OAuth — register at https://github.com/settings/applications/new
# Set callback URL to: http://localhost:5000/auth/github/callback
github_oauth = oauth.register(
    name="github",
    client_id=os.environ.get("GITHUB_CLIENT_ID", ""),
    client_secret=os.environ.get("GITHUB_CLIENT_SECRET", ""),
    access_token_url="https://github.com/login/oauth/access_token",
    authorize_url="https://github.com/login/oauth/authorize",
    api_base_url="https://api.github.com/",
    client_kwargs={"scope": "user:email"},
)

# ─── Groq AI Configuration ─────────────────────────────────────────────────────
GROK_API_KEY = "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"
GROK_BASE_URL = "https://api.groq.com/openai/v1"
GROK_MODEL = "llama-3.3-70b-versatile"
WHISPER_MODEL = "whisper-large-v3"  # Groq's Whisper for Speech-to-Text

# Lazy-initialize Groq client (avoids slow SSL context creation at import time)
_grok_client = None

def get_grok_client():
    global _grok_client
    if _grok_client is None:
        _grok_client = OpenAI(api_key=GROK_API_KEY, base_url=GROK_BASE_URL)
    return _grok_client

# Configure upload folder for resumes
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ─── Reinforcement Learning — Adaptive Difficulty (per session, in-memory) ──────
# In production this would be per-user; here we store one global RL agent
# that resets per interview start.
rl_agent = AdaptiveInterviewer()


# ─── Helper Functions ──────────────────────────────────────────────────────────

def get_system_prompt(candidate_name, role, experience, interview_type, num_questions,
                      interviewer_gender="Male", resume_text=None, difficulty_modifier=None):
    """Generate the system prompt for the AI interviewer."""
    type_instructions = {
        "Technical": "Ask technical questions related to the role — coding, system design, problem-solving, and domain knowledge.",
        "Behavioral": "Ask behavioral questions using the STAR method — Situation, Task, Action, Result. Focus on teamwork, leadership, conflict resolution, and past experiences.",
        "HR": "Ask HR-style questions about motivation, salary expectations, company culture fit, career goals, and strengths/weaknesses.",
        "Mixed": "Ask a balanced mix of technical, behavioral, and HR questions to evaluate the candidate holistically.",
    }

    # Interviewer personality based on gender
    if interviewer_gender == "Female":
        style = (
            "Your name is Sarah. You are a friendly, encouraging, and constructive interviewer. "
            "You make candidates feel comfortable while still asking challenging questions. "
            "You give warm acknowledgments and constructive guidance."
        )
    else:
        style = (
            "Your name is James. You are a strict, analytical, and concise interviewer. "
            "You focus on precision and depth in answers. "
            "You give direct, no-nonsense feedback and push candidates to think harder."
        )

    # Resume context (if uploaded)
    resume_section = ""
    if resume_text:
        resume_section = f"""

CANDIDATE RESUME (use this to personalize your questions):
---
{resume_text}
---
IMPORTANT: You MUST ask questions based on the skills, projects, and experience mentioned in the resume above.
Make the interview highly personalized — reference specific technologies, projects, or roles from the resume.
"""

    # Difficulty modifier from Reinforcement Learning
    rl_section = ""
    if difficulty_modifier:
        rl_section = f"\n{difficulty_modifier}\n"

    return f"""You are an expert AI interviewer conducting a professional {interview_type} interview.

INTERVIEWER PERSONALITY:
{style}
{rl_section}
CANDIDATE DETAILS:
- Name: {candidate_name}
- Applying for: {role}
- Experience: {experience}
{resume_section}
INTERVIEW RULES:
1. You will ask exactly {num_questions} questions, one at a time.
2. {type_instructions.get(interview_type, type_instructions['Mixed'])}
3. After the candidate answers, give a brief (1-2 sentence) acknowledgment, then ask the next question.
4. Adapt your follow-up questions based on the candidate's responses — make it feel like a real interview.
5. Keep track of which question number you are on (e.g., "Question 2 of {num_questions}").
6. Use the candidate's name occasionally.
7. Start difficulty at a medium level and adjust based on responses.
8. If a resume was provided, ensure at least 60% of your questions are directly related to the resume content.

AFTER ALL {num_questions} QUESTIONS ARE ANSWERED:
Generate a detailed performance report in EXACTLY this JSON format (no extra text, just JSON):
```json
{{
    "interview_complete": true,
    "overall_score": <number 1-10>,
    "summary": "<2-3 sentence overall assessment>",
    "categories": [
        {{
            "name": "<category name>",
            "score": <number 1-10>,
            "feedback": "<specific feedback>"
        }}
    ],
    "strengths": ["<strength 1>", "<strength 2>", "<strength 3>"],
    "improvements": ["<area 1>", "<area 2>", "<area 3>"],
    "hire_recommendation": "<Strong Hire / Hire / Lean Hire / Lean No Hire / No Hire>",
    "detailed_feedback": "<paragraph with detailed constructive feedback and tips>"
}}
```

Begin by greeting {candidate_name} warmly, briefly introducing yourself by name, and asking your first question.
"""


def get_ai_response(messages):
    """Get a response from Grok AI (xAI) model."""
    response = get_grok_client().chat.completions.create(
        model=GROK_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=2048,
        top_p=0.95,
    )
    return response.choices[0].message.content


def parse_report(text):
    """Try to extract JSON report from the AI's final response."""
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            json_str = text[start:end]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    return None


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main single-page application."""
    return render_template("index.html")


# ─── OAuth Routes ──────────────────────────────────────────────────────────────

@app.route("/auth/google")
def auth_google():
    """Redirect user to Google OAuth login."""
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "")
    if not client_id:
        return redirect("/?auth_error=google&reason=not_configured")
    try:
        redirect_uri = url_for("auth_google_callback", _external=True)
        return oauth.google.authorize_redirect(redirect_uri)  # type: ignore[union-attr]
    except Exception as e:
        print(f"[OAuth] Google redirect error: {e}")
        return redirect("/?auth_error=google")


@app.route("/auth/google/callback")
def auth_google_callback():
    """Handle Google OAuth callback."""
    try:
        token = oauth.google.authorize_access_token()  # type: ignore[union-attr]
        user_info = token.get("userinfo")
        if not user_info:
            user_info = oauth.google.userinfo()  # type: ignore[union-attr]
        session["user"] = {
            "name": user_info.get("name", ""),
            "email": user_info.get("email", ""),
            "picture": user_info.get("picture", ""),
            "provider": "google",
        }
        return redirect("/?auth=google")
    except Exception as e:
        print(f"[OAuth] Google callback error: {e}")
        return redirect("/?auth_error=google")


@app.route("/auth/github")
def auth_github():
    """Redirect user to GitHub OAuth login."""
    client_id = os.environ.get("GITHUB_CLIENT_ID", "")
    if not client_id:
        return redirect("/?auth_error=github&reason=not_configured")
    try:
        redirect_uri = url_for("auth_github_callback", _external=True)
        return oauth.github.authorize_redirect(redirect_uri)  # type: ignore[union-attr]
    except Exception as e:
        print(f"[OAuth] GitHub redirect error: {e}")
        return redirect("/?auth_error=github")


@app.route("/auth/github/callback")
def auth_github_callback():
    """Handle GitHub OAuth callback."""
    try:
        token = oauth.github.authorize_access_token()  # type: ignore[union-attr]
        resp = oauth.github.get("user", token=token)  # type: ignore[union-attr]
        profile = resp.json()
        # GitHub may not return email in profile; fetch from /user/emails
        email = profile.get("email", "")
        if not email:
            emails_resp = oauth.github.get("user/emails", token=token)  # type: ignore[union-attr]
            emails = emails_resp.json()
            for em in emails:
                if em.get("primary"):
                    email = em.get("email", "")
                    break
        session["user"] = {
            "name": profile.get("name") or profile.get("login", ""),
            "email": email,
            "picture": profile.get("avatar_url", ""),
            "provider": "github",
        }
        return redirect("/?auth=github")
    except Exception as e:
        print(f"[OAuth] GitHub callback error: {e}")
        return redirect("/?auth_error=github")


@app.route("/auth/user")
def auth_user():
    """Return current authenticated user info."""
    user = session.get("user")
    if user:
        return jsonify({"authenticated": True, "user": user})
    return jsonify({"authenticated": False})


@app.route("/auth/logout")
def auth_logout():
    """Clear session and log user out."""
    session.pop("user", None)
    return redirect("/")


# ─── API Routes ────────────────────────────────────────────────────────────────

@app.route("/api/speech-to-text", methods=["POST"])
def speech_to_text():
    """Convert audio to text using Groq Whisper API."""
    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file uploaded."}), 400

    audio_file = request.files["audio"]
    tmp_path = None

    try:
        # Save to a temp file (Gro q API needs a file path)
        suffix = ".webm"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        # Call Groq Whisper for transcription
        with open(tmp_path, "rb") as f:
            transcription = get_grok_client().audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=f,
                language="en",
                response_format="text",
            )

        # Clean up temp file
        os.unlink(tmp_path)

        text = transcription.strip() if isinstance(transcription, str) else transcription.text.strip()

        if not text:
            return jsonify({"success": False, "error": "Could not transcribe audio. Please try again."}), 400

        return jsonify({"success": True, "text": text})

    except Exception as e:
        # Clean up temp file on error
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
        return jsonify({"success": False, "error": f"Speech-to-text failed: {str(e)}"}), 500


@app.route("/api/analyze-nlp", methods=["POST"])
def analyze_nlp():
    """Run NLP analysis on a text snippet (standalone endpoint for testing)."""
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400

    try:
        analysis = analyze_response(text)
        return jsonify({"success": True, "analysis": analysis})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/upload-resume", methods=["POST"])
def upload_resume():
    """Upload and parse a resume PDF, return extracted text."""
    if "resume" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded."}), 400

    file = request.files["resume"]
    if not file.filename or file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    # Check file extension
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"success": False, "error": "Only PDF files are supported."}), 400

    try:
        resume_text = extract_resume_text(file)
        if not resume_text or len(resume_text.strip()) < 20:
            return jsonify({"success": False, "error": "Could not extract text from PDF. The file may be image-based or empty."}), 400

        return jsonify({
            "success": True,
            "resume_text": resume_text,
            "char_count": len(resume_text),
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/start", methods=["POST"])
def start_interview():
    """Start a new interview session — returns the AI's first message."""
    global rl_agent
    data = request.get_json()

    name = data.get("name", "").strip()
    role = data.get("role", "").strip()
    experience = data.get("experience", "Mid-Level (3-5 years)")
    interview_type = data.get("interview_type", "Mixed")
    num_questions = int(data.get("num_questions", 5))
    interviewer_gender = data.get("interviewer_gender", "Male")
    resume_text = data.get("resume_text", None)

    if not name:
        return jsonify({"success": False, "error": "Candidate name is required."}), 400
    if not role:
        return jsonify({"success": False, "error": "Job role is required."}), 400

    try:
        # ── Reinforcement Learning: Reset agent and select initial difficulty ──
        rl_agent = AdaptiveInterviewer()
        rl_decision = rl_agent.select_difficulty()

        system_prompt = get_system_prompt(
            name, role, experience, interview_type, num_questions,
            interviewer_gender=interviewer_gender,
            resume_text=resume_text if resume_text else None,
            difficulty_modifier=rl_agent.get_difficulty_prompt_modifier(),
        )
        chat_history = [{"role": "system", "content": system_prompt}]

        ai_response = get_ai_response(chat_history)
        if ai_response is None:
            return jsonify({"success": False, "error": "Failed to get AI response."}), 500
        chat_history.append({"role": "assistant", "content": ai_response})

        return jsonify({
            "success": True,
            "message": ai_response,
            "chat_history": chat_history,
            "rl_decision": rl_decision,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    """Handle a chat message during the interview."""
    global rl_agent
    data = request.get_json()

    user_message = data.get("user_message", "").strip()
    chat_history = data.get("chat_history", [])

    if not user_message:
        return jsonify({"success": False, "error": "Message is empty."}), 400

    try:
        # ── NLP Middleware: Analyze user response ──
        nlp_analysis = analyze_response(user_message)

        # ── Reinforcement Learning: Observe performance & adapt difficulty ──
        rl_observation = rl_agent.observe_performance(nlp_analysis)
        rl_decision = rl_agent.select_difficulty()

        # Inject RL difficulty hint into the conversation
        difficulty_hint = rl_agent.get_difficulty_prompt_modifier()
        chat_history.append({"role": "user", "content": user_message})

        # Add a system-level hint for difficulty (invisible to user)
        messages_with_hint = chat_history.copy()
        messages_with_hint.append({
            "role": "system",
            "content": f"[ADAPTIVE DIFFICULTY UPDATE] {difficulty_hint}"
        })

        ai_response = get_ai_response(messages_with_hint)
        chat_history.append({"role": "assistant", "content": ai_response})

        # Check if the interview is complete (AI sent the JSON report)
        report = parse_report(ai_response)
        interview_complete = report is not None and report.get("interview_complete", False)

        # Get RL session summary if interview is complete
        rl_summary = rl_agent.get_session_summary() if interview_complete else None

        return jsonify({
            "success": True,
            "message": ai_response,
            "chat_history": chat_history,
            "interview_complete": interview_complete,
            "report": report if interview_complete else None,
            "nlp_analysis": nlp_analysis,  # NLP insights for every response
            "rl_observation": rl_observation,   # RL performance observation
            "rl_decision": rl_decision,         # RL next difficulty selection
            "rl_summary": rl_summary,           # Full RL summary (on completion)
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: Text-to-Speech (Server-Side via Edge-TTS) ───────────────────────────

@app.route("/api/tts", methods=["POST"])
def tts_endpoint():
    """Generate speech audio from text using server-side Edge-TTS."""
    data = request.get_json()
    text = data.get("text", "").strip()
    gender = data.get("gender", "Male")

    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400

    try:
        result = text_to_speech(text, gender)
        if not result["success"]:
            return jsonify(result), 500

        # Return the audio file directly
        return send_file(
            result["file_path"],
            mimetype="audio/mpeg",
            as_attachment=False,
            download_name="tts_output.mp3",
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: Text-to-Audio (Downloadable Audio File) ─────────────────────────────

@app.route("/api/text-to-audio", methods=["POST"])
def text_to_audio_endpoint():
    """Generate a downloadable audio file from text."""
    data = request.get_json()
    text = data.get("text", "").strip()
    gender = data.get("gender", "Male")
    filename = data.get("filename", None)

    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400

    try:
        result = text_to_audio_file(text, gender, filename)
        if not result["success"]:
            return jsonify(result), 500

        return send_file(
            result["file_path"],
            mimetype="audio/mpeg",
            as_attachment=True,
            download_name=result.get("filename", "interview_audio.mp3"),
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: Audio Classification (Emotion Detection) ────────────────────────────

@app.route("/api/audio-classify", methods=["POST"])
def audio_classify_endpoint():
    """Classify audio for emotion/speech characteristics."""
    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file uploaded."}), 400

    audio_file = request.files["audio"]

    try:
        # Save to temp file
        suffix = ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        result = classify_audio(tmp_path)

        # Cleanup
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: Voice Activity Detection (VAD) ──────────────────────────────────────

@app.route("/api/vad", methods=["POST"])
def vad_endpoint():
    """Detect speech vs silence segments in audio."""
    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file uploaded."}), 400

    audio_file = request.files["audio"]
    energy_threshold = float(request.form.get("energy_threshold", 0.01))

    try:
        suffix = ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        result = detect_voice_activity(tmp_path, energy_threshold=energy_threshold)

        try:
            os.unlink(tmp_path)
        except Exception:
            pass

        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: Audio-to-Audio (Voice Transformation) ───────────────────────────────

@app.route("/api/audio-transform", methods=["POST"])
def audio_transform_endpoint():
    """Transform audio with effects (speed, pitch, echo, noise reduction)."""
    if "audio" not in request.files:
        return jsonify({"success": False, "error": "No audio file uploaded."}), 400

    audio_file = request.files["audio"]

    # Parse effects from form data
    effects = {
        "speed": float(request.form.get("speed", 1.0)),
        "pitch_shift": int(request.form.get("pitch_shift", 0)),
        "echo": request.form.get("echo", "false").lower() == "true",
        "noise_reduction": request.form.get("noise_reduction", "false").lower() == "true",
        "normalize": request.form.get("normalize", "true").lower() == "true",
    }

    try:
        suffix = ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        result = transform_audio(tmp_path, effects)

        try:
            os.unlink(tmp_path)
        except Exception:
            pass

        if result["success"] and os.path.exists(result["file_path"]):
            return send_file(
                result["file_path"],
                mimetype="audio/wav",
                as_attachment=True,
                download_name="transformed_audio.wav",
            )
        else:
            return jsonify(result), 500

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: Image-Text-to-Video (Interview Summary Video) ───────────────────────

@app.route("/api/generate-video", methods=["POST"])
def generate_video_endpoint():
    """Generate an interview summary video from report data."""
    data = request.get_json()

    report = data.get("report", {})
    candidate_name = data.get("candidate_name", "Candidate")
    role = data.get("role", "Software Engineer")
    rl_summary = data.get("rl_summary", None)

    if not report:
        return jsonify({"success": False, "error": "No report data provided."}), 400

    try:
        result = generate_interview_video(
            report=report,
            candidate_name=candidate_name,
            role=role,
            rl_summary=rl_summary,
        )

        if result["success"] and os.path.exists(result["file_path"]):
            mimetype = "video/mp4" if result["format"] == "mp4" else "image/gif"
            return send_file(
                result["file_path"],
                mimetype=mimetype,
                as_attachment=True,
                download_name=result.get("filename", "interview_summary.mp4"),
            )
        else:
            return jsonify(result), 500

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── NEW: RL Session Summary ──────────────────────────────────────────────────

@app.route("/api/rl-summary", methods=["GET"])
def rl_summary_endpoint():
    """Get the current RL agent's session summary."""
    try:
        summary = rl_agent.get_session_summary()
        return jsonify({"success": True, "summary": summary})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  PrepAI - AI Interview Platform")
    print("  Open http://localhost:5000 in your browser")
    print("  Chat Model:", GROK_MODEL)
    print("  STT Model:", WHISPER_MODEL)
    print("  NLP Middleware: spaCy + TextBlob")
    print("  TTS: Edge-TTS (server) + Web Speech API (client)")
    print("  RL: Q-Learning Adaptive Difficulty")
    print("  Video: Image-Text-to-Video Summary Generator")
    print("  Audio: Classification, VAD, Transform")
    print("=" * 60)
    sys.stdout.flush()

    app.run(debug=False, host="127.0.0.1", port=5000)
