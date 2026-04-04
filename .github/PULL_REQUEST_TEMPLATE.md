## Summary

- What changed?
- Why was this needed?

## Checklist

- [ ] I ran `ruff check src/ tests/`
- [ ] I ran `ruff format --check src/ tests/`
- [ ] I ran `pytest tests/ -v --tb=short`
- [ ] I ran `koelab validate-registry` if I changed `registry/models.json`
- [ ] I ran `koelab doctor` if I changed optional runtime setup, TTS integrations, or install guidance
- [ ] I updated `README.md` if the user workflow changed
- [ ] I updated `THIRD_PARTY_NOTICES.md` if attribution or model licensing changed

## Model Registry Notes

If this PR adds or edits a model entry, include:

- Task type: `voice-conversion` or `tts`
- Engine name
- Upstream repository / model card
- License and redistribution notes
- Any new install steps or runtime dependencies
