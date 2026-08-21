import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'insightx_secret_key_12345'
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    # Check if running on Vercel environment
    IS_VERCEL = os.environ.get('VERCEL') == '1' or os.environ.get('VERCEL_ENV') is not None
    
    # Database configuration
    if os.environ.get('DATABASE_URL'):
        SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL').replace('postgres://', 'postgresql://')
    elif IS_VERCEL:
        SQLALCHEMY_DATABASE_URI = 'sqlite:///' + os.path.join('/tmp', 'insightx.db')
    else:
        SQLALCHEMY_DATABASE_URI = 'sqlite:///' + os.path.join(BASE_DIR, 'insightx.db')
        
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Dynamic folder paths (use /tmp for Vercel serverless execution)
    STORAGE_BASE = '/tmp' if IS_VERCEL else BASE_DIR
    UPLOAD_FOLDER = os.path.join(STORAGE_BASE, 'uploads')
    REPORTS_FOLDER = os.path.join(STORAGE_BASE, 'reports')
    EXPORTS_FOLDER = os.path.join(STORAGE_BASE, 'exports')
