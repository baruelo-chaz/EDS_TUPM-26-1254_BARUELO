
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import InputRequired, Email, Length


class RegisterForm(FlaskForm):

    email = StringField(
        'Email',
        validators=[
            InputRequired(),
            Email(),
            Length(max=150)
        ]
    )

    password = PasswordField(
        'Password',
        validators=[
            InputRequired(),
            Length(min=8, max=128)
        ]
    )

    submit = SubmitField('Register')


class LoginForm(FlaskForm):

    email = StringField(
        'Email',
        validators=[
            InputRequired(),
            Email(),
            Length(max=150)
        ]
    )

    password = PasswordField(
        'Password',
        validators=[InputRequired()]
    )

    submit = SubmitField('Login')


class LogoutForm(FlaskForm):

    submit = SubmitField('Logout')
