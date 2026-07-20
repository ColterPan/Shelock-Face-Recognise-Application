# Architecture

## Scope (read this first)

This tool searches for **your own** face online — it helps answer "does my
photo appear somewhere I don't know about" or "am I being impersonated."

It deliberately does **not**:
- scrape Facebook, LinkedIn, Instagram, or any social platform directly
- build or persist a database of other people's faces
- identify strangers from a webcam feed

It uses an official, ToS-compliant reverse-image-search API (Google Cloud
Vision's Web Detection feature) to find where a photo already appears on the
public web, then runs local face verification on the results to turn "visually
similar images" into an actual confidence score. Nothing is stored beyond the
lifetime of a single search request — no database, no history, no persisted
embeddings.

If you're tempted to point this at someone else's photo to find out who they
are: that's out of scope by design, and is the part of this idea that carries
real legal exposure (biometric privacy laws like Illinois BIPA and the EU
GDPR don't have a "small scale" exception, and it's the exact model that got
Clearview AI sued and banned in multiple countries). See the README for more.

## Components

```
Browser (webcam / file upload)
        │  POST image
        ▼
FastAPI backend
        │
        ├─ face_engine.py   — local face detection + embedding (deepface)
        │                      validates exactly one face is present
        │
        ├─ search_client.py — ReverseImageSearchClient interface
        │                      + GoogleVisionWebDetectionClient
        │                      calls Vision API's WEB_DETECTION feature,
        │                      returns candidate image/page URLs
        │
        └─ verify.py         — downloads each candidate image, runs
                                face_engine on it, computes cosine similarity
                                against the query embedding, filters/ranks
        │
        ▼
JSON results: [{source_page_url, image_url, confidence_pct}, ...]
        │
        ▼
Browser renders side-by-side comparison grid
```

## Key decisions

- **Google Cloud Vision Web Detection** over TinEye (no free tier, $200/mo
  minimum) or Bing Visual Search (retired August 2025). Requires a GCP
  project with billing enabled (first 1000 units/month free). The client is
  built behind a small interface so another provider can be swapped in later.
- **deepface** over `face_recognition` (dlib — requires a C++ build
  toolchain on Windows) or `insightface` (inconsistent/unverified Windows
  wheel support as of this writing). deepface pip-installs cleanly on
  Windows via TensorFlow + OpenCV prebuilt wheels, and its `represent()` /
  `verify()` functions give us embeddings and similarity scoring directly.
- **FastAPI + plain HTML/JS** — no frontend build step, `getUserMedia` for
  webcam capture, keeps the capture milestone trivial to run and test.
- **Nothing persisted.** Query image, its embedding, and all downloaded
  candidate images/embeddings live only in server memory for the duration of
  one request. This is a design constraint, not a missing feature.

## Milestones

See the project README for the milestone-by-milestone build plan (M0-M6).
