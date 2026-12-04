# SOCA: A Conversational Agent for Facility Location Problems

[![DOI](https://img.shields.io/badge/DOI-10.3390%2Fijgi15110494-blue)](https://doi.org/10.3390/ijgi15110494)

Describe a facility location problem in plain language. SOCA fetches the data, builds the model, solves it with mixed-integer programming, and shows the result on a map.

> "Place 5 fire stations in Manhattan to minimize average response distance."

## Features

- **Four classic models:** P-Median, P-Center, MCLP (Maximal Covering), LSCP (Location Set Covering)
- **Conversational setup:** a Gemini agent (Google ADK) turns requests into structured tool calls and asks for confirmation before solving
- **Automatic data:** boundaries, population, and POIs from Overture Maps, OpenStreetMap, and HDX
- **Road-network distances** by default, with geodesic fallback
- **Your own data:** upload CSV, GeoJSON, or zipped Shapefiles
- **Beyond the objective:** equity metrics, sensitivity analysis, and a reproducibility log for every run
- **Export** to GeoJSON, CSV, or PDF

## Quick start

Requires Python 3.10+, Node.js 20+, and a [Gemini API key](https://aistudio.google.com/). Gurobi is used if licensed; PuLP otherwise.

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # set GEMINI_API_KEY
```

Run the backend and frontend in two terminals:

```bash
uvicorn backend.main:app --reload --port 8000
```

```bash
cd frontend && npm install && npm run dev
```

Open http://localhost:3000.

### Docker

```bash
docker build -t soca .
docker run --rm -p 8080:8080 -e GEMINI_API_KEY=your_key soca
```

Open http://localhost:8080. See [`deploy/README.md`](deploy/README.md) for details.

## Project layout

| Path | Contents |
|------|----------|
| `frontend/` | Next.js UI: chat, MapLibre map, sidebar |
| `backend/` | FastAPI REST and SSE API under `/api/*` |
| `agent/` | ADK agent and tools |
| `solvers/` | Optimization models |
| `utils/` | Data fetching, distances, metrics, export |
| `datasets/` | Example data (Manhattan, San Francisco, baseball field) |
| `tests/` | Test suite |
| `app.py` | Legacy Streamlit app (`streamlit run app.py`) |

Architecture overview: [`docs/architecture.md`](docs/architecture.md).

## Tests

```bash
pytest tests/ -v
```

## Citation

If you use SOCA in your research, please cite:

> Cho, S.; Imran, M. SOCA: A Conversational Agent for Facility Location Problems. *ISPRS International Journal of Geo-Information* **2026**, 15(11), 494. https://doi.org/10.3390/ijgi15110494

```bibtex
@article{cho2026soca,
  title   = {SOCA: A Conversational Agent for Facility Location Problems},
  author  = {Cho, Seonga and Imran, Mahad},
  journal = {ISPRS International Journal of Geo-Information},
  volume  = {15},
  number  = {11},
  pages   = {494},
  year    = {2026},
  doi     = {10.3390/ijgi15110494}
}
```

## Contact

Open an issue or email mahad.imran29@gmail.com.
