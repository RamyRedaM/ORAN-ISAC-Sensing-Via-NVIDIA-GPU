# This system's sensing inside NVIDIA's isac-dapp-002 container.
# Build NVIDIA's image first (aerial-isac-sdk/dapps/isac-dapp-002: ./restart_script.sh -b), then:
#   docker build -f dapp/droneisac-srs/Dockerfile -t isac-dapp-002-droneisac:latest .
# from the root of this repository.
FROM isac-dapp-002:latest
COPY droneisac /opt/droneisac/droneisac
COPY pyproject.toml README.md /opt/droneisac/
RUN pip install --no-cache-dir -e /opt/droneisac && pip install --no-cache-dir "cupy-cuda12x"
# NVIDIA's deploy script writes the model from a template: point it at this one.
COPY dapp/droneisac-srs/droneisac_srs_model.py /opt/src/applications/isac-dapp-002/scripts/isac_srs_model.py
COPY dapp/droneisac-srs/config/ /opt/src/applications/isac-dapp-002/config/droneisac/
