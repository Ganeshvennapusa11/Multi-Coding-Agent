import os


# Legacy tests patch model calls; collection must not require a real API key.
os.environ.setdefault('GROQ_API_KEY', 'test-only-not-a-real-key')
