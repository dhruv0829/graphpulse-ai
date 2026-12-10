# GraphPulse AI

GraphPulse AI is a FastAPI application for node classification on the Cora citation network. It runs a graph convolutional network exported to ONNX Runtime and serves a lightweight web interface with the bundled Cora features and edges.

## Stack
- FastAPI
- ONNX Runtime
- NumPy
- Cora citation-network data

## Run locally
1. Install the packages in `requirements.txt`.
2. From the repository root, run `uvicorn main:app --reload`.
3. Open `http://127.0.0.1:8000`.

The ONNX model and Cora data files are expected to remain alongside `main.py` as included in this repository.
