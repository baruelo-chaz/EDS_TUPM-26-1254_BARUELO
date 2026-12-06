
# ==========================================
# REN-01 WIND TURBINE MONITORING SYSTEM
# Student: BARUELO
# Student ID: TUPM-26-1254
# ==========================================

# 1. IMPORT LIBRARIES

import os
import secrets
from pathlib import Path

from flask import (
    Flask, render_template,
    redirect, url_for, flash
)

from flask_login import (
    LoginManager, login_user,
    login_required, logout_user,
    current_user
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from sqlalchemy.exc import IntegrityError

from forms import RegisterForm, LoginForm
from models import db, User

from app_original import (
    load_dashboard_data,
    load_anomaly_data
)


# ==========================================
# 2. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__, instance_relative_config=True)

os.makedirs(app.instance_path, exist_ok=True)

secret_path = Path(app.instance_path) / "secret_key"

if not secret_path.exists():
    secret_path.write_text(secrets.token_hex(32))
    secret_path.chmod(0o600)

app.config["SECRET_KEY"] = secret_path.read_text().strip()

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" +
    os.path.join(app.instance_path, "app.db")
)

app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False


# ==========================================
# 3. DATABASE AND LOGIN MANAGER
# ==========================================

db.init_app(app)

login_manager = LoginManager(app)

login_manager.login_view = "login"

login_manager.login_message = (
    "Please log in to access this page."
)


@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (ValueError, TypeError):
        return None


with app.app_context():
    db.create_all()


# ==========================================
# 4. HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("home.html")


# ==========================================
# 5. WIND TURBINE DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    try:

        summary, turbine_stats = load_dashboard_data()

        (
            anomaly_overview,
            turbine_anomalies,
            recent_anomalies,
            anomaly_status
        ) = load_anomaly_data()

        return render_template(
            "dashboard.html",
            summary=summary,
            turbines=turbine_stats,
            anomaly=anomaly_overview,
            turbine_anomalies=turbine_anomalies,
            recent_anomalies=recent_anomalies,
            anomaly_status=anomaly_status,
            error=None
        )

    except (FileNotFoundError, ValueError, KeyError) as e:

        return render_template(
            "dashboard.html",
            summary=None,
            turbines=[],
            anomaly=None,
            turbine_anomalies=[],
            recent_anomalies=[],
            anomaly_status="Unavailable",
            error=str(e)
        )


# ==========================================
# 6. ANALYSIS PAGE
# ==========================================

@app.route("/analysis")
@login_required
def analysis():
    return render_template("analysis.html")


# ==========================================
# 7. METHODOLOGY PAGE
# ==========================================

@app.route("/methodology")
def methodology():
    return render_template("methodology.html")


# ==========================================
# 8. REFERENCES PAGE
# ==========================================

@app.route("/references")
def references():
    return render_template("references.html")


# ==========================================
# 9. USER REGISTRATION
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegisterForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        existing_user = User.query.filter_by(
            email=email
        ).first()

        if existing_user:
            flash("Email is already registered.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(
            form.password.data
        )

        user = User(
            email=email,
            password=hashed_password
        )

        db.session.add(user)

        try:
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            flash("Unable to register this account.")
            return render_template(
                "register.html", form=form
            )

        flash("Registration successful. Please log in.")

        return redirect(url_for("login"))

    return render_template(
        "register.html",
        form=form
    )


# ==========================================
# 10. USER LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()

    if form.validate_on_submit():

        email = form.email.data.strip().lower()

        user = User.query.filter_by(
            email=email
        ).first()

        if user and check_password_hash(
            user.password,
            form.password.data
        ):

            login_user(user)

            flash("Login successful.")

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.")

    return render_template(
        "login.html",
        form=form
    )


# ==========================================
# 11. USER LOGOUT
# ==========================================

@app.route("/logout")
@login_required
def logout():

    logout_user()

    flash("You have been logged out.")

    return redirect(url_for("home"))


# ==========================================
# 12. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
