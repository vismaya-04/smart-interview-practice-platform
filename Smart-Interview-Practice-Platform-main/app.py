import os
import random
import json
import difflib
import re
from datetime import datetime
from functools import wraps

from dotenv import load_dotenv
from flask import Flask, abort, flash, redirect, render_template, request, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "development-secret-change-me")
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv(
    "DATABASE_URL", "sqlite:///smart_interview.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_recycle": 300,
    "pool_pre_ping": True,
}

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to continue."


@app.context_processor
def inject_admin_email():
    return dict(ADMIN_EMAIL=os.getenv("ADMIN_EMAIL"))


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    target_role = db.Column(db.String(100))
    is_admin = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Question(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    question_text = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(50), nullable=False)
    difficulty = db.Column(db.String(20), nullable=False)
    expected_answer = db.Column(db.Text, nullable=False)
    keywords = db.Column(db.String(255), nullable=False)
    is_ai_generated = db.Column(db.Boolean, nullable=False, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class InterviewSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    category = db.Column(db.String(50), nullable=False)
    difficulty = db.Column(db.String(20), nullable=False)
    target_role = db.Column(db.String(100))
    total_questions = db.Column(db.Integer, nullable=False)
    current_question = db.Column(db.Integer, default=0)
    status = db.Column(db.String(20), default="in_progress")
    score = db.Column(db.Integer, default=0)
    ai_analysis_json = db.Column(db.Text)
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)
    user = db.relationship("User")
    answers = db.relationship("InterviewAnswer", backref="session", lazy=True, cascade="all, delete-orphan")


class InterviewAnswer(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("interview_session.id"), nullable=False)
    question_id = db.Column(db.Integer, db.ForeignKey("question.id"), nullable=False)
    answer_text = db.Column(db.Text, nullable=False)
    question_order = db.Column(db.Integer, nullable=False)
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)
    question = db.relationship("Question")


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def admin_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if not current_user.is_authenticated:
            return login_manager.unauthorized()
        if current_user.email != os.getenv("ADMIN_EMAIL"):
            flash("Administrator access is required for that page.", "warning")
            return redirect(url_for("dashboard"))
        return view(*args, **kwargs)
    return wrapped_view


def evaluate_answer(answer):
    """Return transparent rule-based feedback; an AI evaluation can replace this later."""
    answer_words = answer.answer_text.lower()
    keywords = [word.strip().lower() for word in answer.question.keywords.split(",") if word.strip()]
    matched = [word for word in keywords if word in answer_words]
    keyword_score = (len(matched) / len(keywords) * 75) if keywords else 0
    length_score = min(len(answer.answer_text.split()) / 40 * 25, 25)
    score = round(keyword_score + length_score)

    missing = [word for word in keywords if word not in matched]
    if score >= 75:
        feedback = "Strong response. You covered most of the important points clearly."
    elif score >= 45:
        feedback = "Good start. Add more relevant technical points to make the answer stronger."
    else:
        feedback = "Needs improvement. Give a more detailed answer and include the key concepts."
    return {"score": score, "matched": matched, "missing": missing, "feedback": feedback}


def get_ai_interview_analysis(session, answers):
    """Ask Gemini for a structured interview review; return None on any safe fallback."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None, "Gemini API key is not configured."
    if not genai or not types:
        return None, "Gemini library is not installed yet."

    transcript = "\n\n".join(
        f"Question {index + 1}: {answer.question.question_text}\n"
        f"Reference points: {answer.question.expected_answer}\n"
        f"Candidate answer: {answer.answer_text}"
        for index, answer in enumerate(answers)
    )
    feedback_schema = {
        "type": "object",
        "properties": {
            "overall_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "overall_feedback": {"type": "string"},
            "strengths": {"type": "array", "items": {"type": "string"}},
            "improvements": {"type": "array", "items": {"type": "string"}},
            "answers": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "score": {"type": "integer", "minimum": 0, "maximum": 100},
                        "feedback": {"type": "string"},
                    },
                    "required": ["score", "feedback"],
                },
            },
        },
        "required": ["overall_score", "overall_feedback", "strengths", "improvements", "answers"],
    }
    prompt = f"""You are a professional interview coach evaluating a {session.difficulty} {session.category} interview.
Evaluate only the candidate answers below. Be constructive, accurate, and concise. Do not invent experience or claim certainty.
Use 0-100 scores. Provide at most three short strengths and three short improvements. Include exactly {len(answers)} answer evaluations in the same order.

Interview transcript:
{transcript}"""
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        genai_errors = None
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=feedback_schema,
                max_output_tokens=1500,
            ),
        )
        response_text = (response.text or "").strip()
        if not response_text:
            raise json.JSONDecodeError("Empty response", "", 0)
        try:
            analysis = json.loads(response_text)
        except json.JSONDecodeError:
            start = response_text.find("{")
            end = response_text.rfind("}")
            if start != -1 and end != -1 and end > start:
                analysis = json.loads(response_text[start:end + 1])
            else:
                raise
        if not isinstance(analysis.get("answers"), list) or len(analysis["answers"]) != len(answers):
            return None, "Gemini returned an incomplete evaluation."
        analysis["overall_score"] = max(0, min(100, int(analysis.get("overall_score", 0))))
        return analysis, None
    except Exception as error:
        # Handle specific Gemini SDK errors for better logging
        error_name = type(error).__name__
        if genai_errors and isinstance(error, genai_errors.APIError):
            app.logger.warning("Gemini API error (HTTP %d): %s", getattr(error, 'status_code', 'unknown'), error)
            return None, f"Gemini API error: {error.message if hasattr(error, 'message') else 'Service unavailable'}"
        elif genai_errors and isinstance(error, (genai_errors.ClientError, genai_errors.ServerError)):
            app.logger.warning("Gemini server error: %s", error)
            return None, "Gemini service is temporarily unavailable."
        elif isinstance(error, json.JSONDecodeError):
            app.logger.warning("Gemini returned invalid JSON: %s", error)
            return None, "Gemini returned invalid response format."
        # Network/SSL/other unexpected errors - fallback to local evaluation
        app.logger.warning("Gemini question generation unavailable: %s", error_name)
        return None, "Gemini is temporarily unavailable. Check the Flask terminal for details."


_STOP_WORDS = frozenset([
    "what", "how", "why", "when", "where", "who", "which", "whom",
    "explain", "describe", "define", "difference", "compare",
    "tell", "discuss", "outline", "summarize", "list", "name",
    "state", "mention", "give", "provide", "identify",
    "about", "the", "a", "an", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "can",
    "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "and", "or", "but", "not", "if", "then", "than", "so",
])


def _normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def is_duplicate_question(data, session):
    new_text = _normalize_text(data["question_text"])
    new_keywords = data.get("keywords", [])
    if isinstance(new_keywords, str):
        new_keywords = [kw.strip().lower() for kw in new_keywords.split(",") if kw.strip()]
    else:
        new_keywords = [str(kw).strip().lower() for kw in new_keywords if str(kw).strip()]
    existing = Question.query.filter_by(
        category=session.category, difficulty=session.difficulty
    ).all()
    used = db.session.query(Question).join(
        InterviewAnswer, InterviewAnswer.question_id == Question.id
    ).filter(InterviewAnswer.session_id == session.id).all()
    all_user_used = db.session.query(Question).join(
        InterviewAnswer, InterviewAnswer.question_id == Question.id
    ).join(
        InterviewSession, InterviewSession.id == InterviewAnswer.session_id
    ).filter(
        InterviewSession.user_id == session.user_id,
        InterviewSession.id != session.id,
    ).all()
    seen = set()
    for q in existing + used + all_user_used:
        if q.id in seen:
            continue
        seen.add(q.id)
        existing_text = _normalize_text(q.question_text)
        similarity = difflib.SequenceMatcher(None, new_text, existing_text).ratio()
        if similarity >= 0.85:
            return True
        if q.keywords:
            existing_kw = set(kw.strip().lower() for kw in q.keywords.split(","))
            if existing_kw:
                overlap = len(set(new_keywords) & existing_kw) / len(existing_kw)
                if overlap >= 0.8:
                    return True
    return False


def generate_ai_question(session):
    """Generate the next role-specific question using the prior interview conversation."""
    try:
        from google.genai import errors as genai_errors
    except ImportError:
        genai_errors = None
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not genai or not types:
        return None
    previous_answers = InterviewAnswer.query.filter_by(session_id=session.id).order_by(
        InterviewAnswer.question_order
    ).all()
    history = "\n\n".join(
        f"Previous question: {item.question.question_text}\nCandidate response: {item.answer_text}"
        for item in previous_answers if item.answer_text
    ) or "No previous responses; this is the opening question."
    schema = {
        "type": "object",
        "properties": {
            "question_text": {"type": "string"},
            "expected_answer": {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["question_text", "expected_answer", "keywords"],
    }
    prompt = f"""You are conducting a live mock interview for a {session.target_role or 'software professional'}.
Generate exactly one {session.difficulty} {session.category} interview question.
Use the previous conversation to avoid repetition and, when helpful, ask a natural follow-up that explores the candidate's answer more deeply.
The question must be professional, answerable in text, and suitable for an MCA student. Do not include greetings, scores, or labels.

Previous conversation:
{history}"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json", response_schema=schema, max_output_tokens=500
            ),
        )
        data = json.loads(response.text)
        if not data.get("question_text") or not data.get("expected_answer") or not data.get("keywords"):
            return None
        if is_duplicate_question(data, session):
            app.logger.warning("Gemini generated question rejected as duplicate")
            return None
        return data
    except json.JSONDecodeError as error:
        app.logger.warning("Gemini AI question returned invalid JSON: %s", error)
        return None
    except Exception as error:
        # Handle specific Gemini SDK errors for better debugging
        error_name = type(error).__name__
        if genai_errors and isinstance(error, genai_errors.APIError):
            app.logger.warning("Gemini API error (HTTP %d) in question generation: %s",
                             getattr(error, 'status_code', 'unknown'), error)
            return None
        if genai_errors and isinstance(error, (genai_errors.ClientError, genai_errors.ServerError)):
            app.logger.warning("Gemini server error in question generation: %s", error)
            return None
        # Network/SSL/other unexpected errors
        app.logger.warning("Gemini question generation unavailable (%s): %s", error_name, error)
        return None


def create_ai_question(data, session):
    question = Question(
        question_text=data["question_text"].strip(),
        category=session.category,
        difficulty=session.difficulty,
        expected_answer=data["expected_answer"].strip(),
        keywords=", ".join(str(item).strip() for item in data["keywords"] if str(item).strip()),
        is_ai_generated=True,
    )
    db.session.add(question)
    db.session.flush()
    return question


def add_next_interview_question(session):
    generated = generate_ai_question(session)
    if generated:
        question = create_ai_question(generated, session)
    else:
        # Get all question IDs already used in this session by querying the database
        # (includes answers added in prior requests and the current answer being answered)
        used_ids = [item.question_id for item in InterviewAnswer.query.filter_by(session_id=session.id).all()]
        query = Question.query.filter_by(
            category=session.category, difficulty=session.difficulty, is_ai_generated=False
        )
        if used_ids:
            query = query.filter(~Question.id.in_(used_ids))
        choices = query.all()
        # Fallback to any non-AI question if category/difficulty filter yields nothing
        if not choices:
            choices = Question.query.filter_by(is_ai_generated=False)
            if used_ids:
                choices = choices.filter(~Question.id.in_(used_ids))
            choices = choices.all()
        question = random.choice(choices) if choices else None
    if question is None:
        return False
    db.session.add(InterviewAnswer(
        session_id=session.id,
        question_id=question.id,
        question_order=session.current_question,
        answer_text="",
    ))
    return True


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        target_role = request.form.get("target_role", "").strip()

        if not name or not email or not password:
            flash("Please complete all required fields.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "danger")
        else:
            user = User(name=name, email=email, target_role=target_role)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user)
            flash("Welcome! Your account has been created.", "success")
            return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")
    return render_template("login.html")


@app.route("/dashboard")
@login_required
def dashboard():
    completed_sessions = InterviewSession.query.filter_by(
        user_id=current_user.id, status="completed"
    ).order_by(InterviewSession.completed_at.desc()).all()
    average_score = round(sum(item.score for item in completed_sessions) / len(completed_sessions)) if completed_sessions else 0
    return render_template(
        "dashboard.html",
        completed_count=len(completed_sessions),
        average_score=average_score,
        latest_session=completed_sessions[0] if completed_sessions else None,
    )


@app.route("/questions")
@login_required
def questions():
    category = request.args.get("category", "")
    difficulty = request.args.get("difficulty", "")
    query = Question.query
    if category:
        query = query.filter_by(category=category)
    if difficulty:
        query = query.filter_by(difficulty=difficulty)
    question_list = query.order_by(Question.created_at.desc()).all()
    categories = [item[0] for item in db.session.query(Question.category).distinct().all()]
    return render_template(
        "questions.html",
        questions=question_list,
        categories=categories,
        selected_category=category,
        selected_difficulty=difficulty,
    )


@app.route("/questions/add", methods=["GET", "POST"])
@login_required
@admin_required
def add_question():
    if request.method == "POST":
        question_text = request.form.get("question_text", "").strip()
        category = request.form.get("category", "").strip()
        difficulty = request.form.get("difficulty", "").strip()
        expected_answer = request.form.get("expected_answer", "").strip()
        keywords = request.form.get("keywords", "").strip()
        if not all([question_text, category, difficulty, expected_answer, keywords]):
            flash("Please complete every field.", "danger")
        else:
            question = Question(
                question_text=question_text,
                category=category,
                difficulty=difficulty,
                expected_answer=expected_answer,
                keywords=keywords,
            )
            db.session.add(question)
            db.session.commit()
            flash("Question added to the question bank.", "success")
            return redirect(url_for("questions"))
    return render_template("add_question.html")


@app.route("/admin")
@login_required
@admin_required
def admin_dashboard():
    users = User.query.order_by(User.created_at.desc()).all()
    recent_sessions = InterviewSession.query.filter_by(status="completed").order_by(
        InterviewSession.completed_at.desc()
    ).limit(6).all()
    return render_template(
        "admin_dashboard.html",
        users=users,
        recent_sessions=recent_sessions,
        user_count=User.query.count(),
        question_count=Question.query.count(),
        interview_count=InterviewSession.query.filter_by(status="completed").count(),
    )


@app.route("/admin/questions/<int:question_id>/delete", methods=["POST"])
@login_required
@admin_required
def delete_question(question_id):
    question = db.session.get(Question, question_id)
    if question is None:
        abort(404)
    if InterviewAnswer.query.filter_by(question_id=question.id).first():
        flash("This question cannot be deleted because it is used in an interview record.", "warning")
    else:
        db.session.delete(question)
        db.session.commit()
        flash("Question deleted.", "success")
    return redirect(url_for("questions"))


@app.route("/interview/start", methods=["GET", "POST"])
@login_required
def start_interview():
    if request.method == "POST":
        category = request.form.get("category", "")
        difficulty = request.form.get("difficulty", "")
        previously_used_ids = [qid for qid, in db.session.query(InterviewAnswer.question_id).join(
            InterviewSession, InterviewSession.id == InterviewAnswer.session_id
        ).filter(InterviewSession.user_id == current_user.id).all()]
        available = Question.query.filter_by(category=category, difficulty=difficulty)
        if previously_used_ids:
            available = available.filter(~Question.id.in_(previously_used_ids))
        available = available.all()
        if not available:
            available = Question.query.filter_by(category=category)
            if previously_used_ids:
                available = available.filter(~Question.id.in_(previously_used_ids))
            available = available.all()
        if not available:
            available = Question.query.filter_by(category=category, difficulty=difficulty).all()
        if not available:
            available = Question.query.all()
        if not available:
            flash("No questions are available. Add some questions first.", "warning")
            return redirect(url_for("start_interview"))
        initial_question = random.choice(available)
        session = InterviewSession(
            user_id=current_user.id,
            category=category,
            difficulty=difficulty,
            target_role=current_user.target_role,
            total_questions=1,  # Will be incremented as questions are added
        )
        db.session.add(session)
        db.session.flush()
        db.session.add(InterviewAnswer(
            session_id=session.id,
            question_id=initial_question.id,
            question_order=0,
            answer_text="",
        ))
        db.session.commit()
        return redirect(url_for("take_interview", session_id=session.id))
    categories = [item[0] for item in db.session.query(Question.category).distinct().all()]
    return render_template("start_interview.html", categories=categories)


@app.route("/interview/<int:session_id>", methods=["GET", "POST"])
@login_required
def take_interview(session_id):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    if session.status == "completed":
        return redirect(url_for("interview_result", session_id=session.id))
    answer = InterviewAnswer.query.filter_by(
        session_id=session.id, question_order=session.current_question
    ).first_or_404()
    if request.method == "POST":
        answer_text = request.form.get("answer_text", "").strip()
        if not answer_text:
            flash("Please enter an answer before continuing.", "danger")
        else:
            answer.answer_text = answer_text
            session.current_question += 1
            # Try to add a follow-up question (AI-generated or fallback from existing bank)
            # Interview ends after 3 questions maximum (enough for meaningful feedback)
            if session.current_question < 3:
                added = add_next_interview_question(session)
                # Increment total only if a question was actually added
                if added:
                    session.total_questions += 1
            # Complete interview when we've reached the goal (3) or no more questions available
            if session.current_question >= session.total_questions or session.current_question >= 3:
                session.status = "completed"
                session.completed_at = datetime.utcnow()
                db.session.commit()
                return redirect(url_for("interview_result", session_id=session.id))
            db.session.commit()
            return redirect(url_for("take_interview", session_id=session.id))
    return render_template("take_interview.html", session=session, answer=answer)


@app.route("/interview/<int:session_id>/result")
@login_required
def interview_result(session_id):
    session = InterviewSession.query.filter_by(id=session_id, user_id=current_user.id).first_or_404()
    answers = InterviewAnswer.query.filter_by(session_id=session.id).order_by(InterviewAnswer.question_order).all()
    evaluations = [evaluate_answer(answer) for answer in answers]
    try:
        ai_analysis = json.loads(session.ai_analysis_json) if session.ai_analysis_json else None
    except json.JSONDecodeError:
        ai_analysis = None
    ai_status_message = None
    if not ai_analysis:
        ai_analysis, ai_status_message = get_ai_interview_analysis(session, answers)
        if ai_analysis:
            session.ai_analysis_json = json.dumps(ai_analysis)
    if ai_analysis:
        for evaluation, ai_answer in zip(evaluations, ai_analysis["answers"]):
            evaluation["score"] = max(0, min(100, int(ai_answer.get("score", evaluation["score"]))))
            evaluation["feedback"] = str(ai_answer.get("feedback", evaluation["feedback"]))
        session.score = ai_analysis["overall_score"]
    else:
        session.score = round(sum(item["score"] for item in evaluations) / len(evaluations)) if evaluations else 0
    db.session.commit()
    return render_template(
        "interview_result.html", session=session, answers=answers, evaluations=evaluations,
        ai_analysis=ai_analysis, ai_status_message=ai_status_message,
    )


@app.route("/reports")
@login_required
def reports():
    sessions = InterviewSession.query.filter_by(
        user_id=current_user.id, status="completed"
    ).order_by(InterviewSession.completed_at.desc()).all()
    category_rows = db.session.query(
        InterviewSession.category,
        db.func.count(InterviewSession.id),
        db.func.avg(InterviewSession.score),
    ).filter_by(user_id=current_user.id, status="completed").group_by(
        InterviewSession.category
    ).all()
    total = len(sessions)
    average = round(sum(item.score for item in sessions) / total) if total else 0
    best_score = max((item.score for item in sessions), default=0)
    return render_template(
        "reports.html",
        sessions=sessions,
        category_rows=category_rows,
        total=total,
        average=average,
        best_score=best_score,
    )


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


with app.app_context():
    db.create_all()
    dialect = db.engine.dialect.name
    # Lightweight development migration for databases created before the admin column existed.
    columns = {column["name"] for column in inspect(db.engine).get_columns("user")}
    if "is_admin" not in columns:
        if dialect == "postgresql":
            db.session.execute(db.text('ALTER TABLE "user" ADD COLUMN is_admin BOOLEAN NOT NULL DEFAULT 0'))
        else:
            db.session.execute(db.text("ALTER TABLE `user` ADD COLUMN is_admin BOOLEAN NOT NULL DEFAULT 0"))
        db.session.commit()
    session_columns = {column["name"] for column in inspect(db.engine).get_columns("interview_session")}
    if "ai_analysis_json" not in session_columns:
        if dialect == "postgresql":
            db.session.execute(db.text('ALTER TABLE "interview_session" ADD COLUMN ai_analysis_json TEXT'))
        else:
            db.session.execute(db.text("ALTER TABLE `interview_session` ADD COLUMN ai_analysis_json TEXT"))
        db.session.commit()
    if Question.query.count() == 0:
        db.session.add_all([
            Question(
                question_text="What is the difference between a list and a tuple in Python?",
                category="Technical",
                difficulty="Easy",
                expected_answer="Lists are mutable, while tuples are immutable. Both can store ordered collections of values.",
                keywords="list,tuple,mutable,immutable,ordered",
            ),
            Question(
                question_text="Explain the purpose of a primary key in a database.",
                category="Technical",
                difficulty="Easy",
                expected_answer="A primary key uniquely identifies every row in a table and cannot contain duplicate or null values.",
                keywords="primary key,unique,row,duplicate,null",
            ),
            Question(
                question_text="Tell me about yourself.",
                category="HR",
                difficulty="Easy",
                expected_answer="Introduce your education, relevant skills, projects, strengths, and career goal in a concise professional manner.",
                keywords="education,skills,project,strength,career",
            ),
            Question(
                question_text="What steps would you take to debug a slow SQL query?",
                category="Technical",
                difficulty="Medium",
                expected_answer="Check the execution plan, indexes, joins, filters, returned columns, and database load before optimizing the query.",
                keywords="execution plan,index,join,filter,optimize",
            ),
        ])
        db.session.commit()


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
