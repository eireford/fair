FROM python:3.12-slim
RUN pip install --no-cache-dir huggingface_hub==2.8.0 && useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user app.py merge.py ./
ENV HF_HOME=/tmp/hf
EXPOSE 7860
CMD ["python", "app.py"]
