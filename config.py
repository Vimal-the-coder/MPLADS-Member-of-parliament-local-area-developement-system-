import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""
    SECRET_KEY = os.getenv('SECRET_KEY', 'fallback-secret-key')
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', 'sqlite:///mplad_guard.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    UPLOAD_FOLDER = os.path.join(os.path.abspath(os.path.dirname(__file__)), 
                                  os.getenv('UPLOAD_FOLDER', 'uploads'))
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))
    ALLOWED_EXTENSIONS = {'csv'}
    MODELS_FOLDER = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'models')
    REPORTS_FOLDER = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'reports')
    MODEL_VERSION = 'IF-v1.0'
    DEBUG = os.getenv('DEBUG', 'False').lower() in ('true', '1', 'yes')
