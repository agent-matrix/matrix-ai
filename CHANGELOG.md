# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Optional catalog read profiles for v1 chat and v2 deliberation. A selected
  read now carries a separate evidence index when this profile is enabled.

### Changed

- No model names in the code or configuration. The best current model of each
  provider is chosen from the provider's own list, refreshed hourly, and
  unusable models are skipped. `GROQ_MODEL` and similar are now optional pins;
  `ALLOW_PREMIUM_MODELS` and `MODEL_MAX_PRICE` control cost.

### Fixed

- Chat and planning work again. The configured Groq and Gemini models were shut
  down in 2026, the Hugging Face models are no longer served, and the Gemini
  call used arguments its SDK rejects. An empty answer, or a stream that breaks
  before its first word, now moves on to the next model.
- Rate limits, CORS, compression and trace IDs are active. A wrong import had
  disabled the whole middleware silently; the service now refuses to start
  without it. A total limit on model calls (`MODEL_CALLS_PER_MIN`, default 120)
  also holds when a client fakes its address.
- One large request can no longer freeze the service: redaction is linear,
  request bodies are limited to 64 KB and questions to 4,000 characters.
- Router streaming returned an empty answer, provider calls had no or long
  timeouts, the re-ranker was loaded again for every question, and the chat
  page could send a question twice.
- Provider errors are logged instead of being shown to visitors, and an answer
  cut off midway is reported as an error.
- One failing Hugging Face host no longer stops the other models, and a model
  that hits a rate limit is tried again after a minute instead of 15.
- Answers on the chat page no longer start with a stray "0".
- Refused requests no longer use up the total limit on model calls, a crafted
  Host header no longer bypasses the limits, and browsers on other sites can
  read a 429.

### Added

- Standardized repository governance files (SECURITY.md, CONTRIBUTING.md,
  CODE_OF_CONDUCT.md, CODEOWNERS, .editorconfig, .gitattributes) as part of
  the Agent-Matrix alive-system synchronization.
