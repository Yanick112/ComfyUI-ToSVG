FROM python:3.12-slim-bookworm
WORKDIR /src
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
ARG VTRACER_VERSION
RUN python -m pip install --no-cache-dir -r requirements.txt "vtracer==${VTRACER_VERSION}"
COPY . .
CMD ["python", "-m", "unittest"]
