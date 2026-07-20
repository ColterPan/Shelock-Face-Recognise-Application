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

Functionally complete and running end-to-end (M0-M5). Remaining polish is
tracked in M6 below.

## Requirements

- Python 3.12
- A Google Cloud project with the Vision API enabled and billing turned on
  (see [docs/architecture.md](docs/architecture.md) — first 1000
  web-detection units/month are free, but billing must be enabled). This is
  only needed for `/api/search`; face detection alone (`/api/capture`) works
  without it.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env        # then fill in GOOGLE_APPLICATION_CREDENTIALS
```

Setting up the Google Cloud side (one-time):
1. Create a GCP project and enable billing (a credit card must be on file,
   even though the first 1000 Vision API units/month are free).
2. Enable the **Cloud Vision API** for that project.
3. Create a service account, grant it a role that can call the Vision API
   (e.g. "Cloud Vision API User"), and download its JSON key.
4. Put that key somewhere local (e.g. `secrets/gcp-service-account.json` —
   already gitignored) and point `GOOGLE_APPLICATION_CREDENTIALS` in `.env`
   at it.

## Usage

```bash
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --app-dir src
```

Then open http://127.0.0.1:8000/ in a browser. Capture a photo with your
webcam or upload one; the page will search for where that face already
appears online and show ranked matches with confidence percentages next to
your photo.

Without GCP credentials configured, `/api/search` returns a clear error
telling you so — face detection itself still works.

## Testing

```bash
.venv\Scripts\python.exe -m pytest
```

All tests mock deepface/network calls, so they run offline without model
downloads or GCP credentials. They verify request validation, error-handling
paths, and the confidence-ranking/filtering logic — they do not (and cannot)
verify that a specific real photo gets correctly matched online, since that
depends on your own consenting photo and live GCP credentials. Test that
yourself by running the app and trying it against your own face.

## Architecture

See [docs/architecture.md](docs/architecture.md).

## Build plan (milestones)

- [X] **M0** — repo scaffold
- [X] **M1** — face detection/embedding module + unit tests
- [X] **M2** — FastAPI backend skeleton + webcam/upload frontend page
- [X] **M3** — Google Vision Web Detection integration
- [X] **M4** — candidate verification pipeline (download, match, score)
- [X] **M5** — results UI (side-by-side comparison, confidence %)
- [ ] **M6** — remaining polish (see open items below)

### Known limitations / open items (M6)
- No rate limiting on `/api/search` — each call spends Vision API quota, so
  don't expose this publicly as-is.
- No retry/backoff on candidate image downloads (verify.py) — a slow host
  just gets dropped as a non-match rather than retried.
- The confidence threshold (`MIN_CONFIDENCE_PERCENT`) hasn't been tuned
  against real-world results yet — adjust it in `.env` based on what you see.

## License

MIT — see [LICENSE](LICENSE).
