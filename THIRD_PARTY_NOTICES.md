# Third-Party Notices

`koelab` is an MIT-licensed wrapper project. Some integrated engines and model weights
come from upstream projects with their own licenses, attribution requirements, and
usage restrictions.

Review the upstream terms before redistribution, hosted deployment, or commercial use.

## Irodori-TTS

- Upstream code: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)
- Integrated model: [Aratako/Irodori-TTS-500M-v2](https://huggingface.co/Aratako/Irodori-TTS-500M-v2)
- Author: Chihiro Arata
- Code license: MIT
- Model license: MIT

Notes:

- `koelab` integrates the upstream inference flow; it does not claim authorship of the model.
- The upstream model card requests citation for research and project use.
- The upstream model card also includes ethical restrictions such as no impersonation without consent and no misinformation.

## XTTS-v2

- Upstream runtime: [coqui-ai/TTS](https://github.com/coqui-ai/TTS)
- Integrated model: [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2)
- Author: Coqui
- Runtime license: MPL-2.0
- Model license: Coqui Public Model License (CPML)

Notes:

- `xtts-v2` is integrated in `koelab` as an experimental multilingual TTS engine.
- The XTTS-v2 model card describes multilingual and cross-language voice cloning use with a short reference clip.
- The XTTS-v2 model is not MIT-licensed. Check the CPML terms before distributing generated outputs in a product or service.

## Voice Cloning Reminder

Only use reference audio that you have the right to use.

- Do not impersonate other people without their explicit consent.
- Do not use synthetic speech for deception, fraud, or misinformation.
