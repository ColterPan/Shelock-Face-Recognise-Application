# Self Face Search

Find out where **your own** face/photo already appears on the public web —
useful for catching impersonation or leaked photos. You provide a photo (via
webcam or upload), the app searches for visual matches using an official
reverse-image-search API, then verifies each candidate locally with face
recognition to give you a real confidence percentage, shown side-by-side so
you can judge for yourself.

## What this is *not*

This is not a tool for identifying strangers, and it does not scrape social
media platforms. Those were explicitly ruled out during planning — scraping
Facebook/LinkedIn/Instagram/Google to build a searchable database of other
people's faces is the Clearview AI model, which has resulted in a $92M BIPA
settlement, a £7.5M UK ICO fine, and bans in multiple countries, because
biometric-privacy law (BIPA, GDPR) doesn't have a "small scale" exception —
liability is per non-consenting person, not per database size. See
[docs/architecture.md](docs/architecture.md) for the full reasoning.

This tool only ever searches for the face you provide, using an official API,
and never persists a database of results.

## Status

Early scaffold. Being built milestone by milestone — see below.

## Requirements

- Python 3.12 (recommended)
- A Google Cloud project with the Vision API enabled and billing turned on
  (see [docs/architecture.md](docs/architecture.md) — first 1000
  web-detection units/month are free, but billing must be enabled)

## Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env        # then fill in GOOGLE_APPLICATION_CREDENTIALS
```

## Usage

Not yet runnable — the FastAPI app and frontend land in milestone M2.

```bash
uvicorn src.app.main:app --reload
```

(placeholder command; will be confirmed once M2 lands)

## Architecture

See [docs/architecture.md](docs/architecture.md).

## Build plan (milestones)

- [X] **M0** — repo scaffold (this commit)
- [X] **M1** — face detection/embedding module + unit tests
- [X] **M2** — FastAPI backend skeleton + webcam/upload frontend page
- [X] **M3** — Google Vision Web Detection integration
- [X] **M4** — candidate verification pipeline (download, match, score)
- [ ] **M5** — results UI (side-by-side comparison, confidence %)
- [ ] **M6** — tests, error handling/logging polish, docs finalization

## License

TBD — add a LICENSE file before publishing publicly.
