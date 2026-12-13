# Works on Hugging Face Spaces (Docker SDK), Render, Railway, Fly.io, any VPS.
FROM python:3.12-slim

# Hugging Face runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
# Train all models at build time so the container starts instantly
RUN python run.py setup

# 7860 = Hugging Face default. Render/Railway override PORT automatically.
ENV HOST=0.0.0.0 PORT=7860 TRUST_PROXY=true
EXPOSE 7860
CMD ["python", "run.py", "start"]
