# jpop-cover-runpod

RunPod Serverless worker for Studio J-Pop Cover Generation:
- **Mel-Band RoFormer (x3)**: Vocals/MR separation, Karaoke backing-harmony removal, and DeReverb studio dry vocal extraction
- **OpenVPI SOME**: Singing-Oriented MIDI extraction
- **VOICEVOX Song Engine**: Headless native Japanese mora-aligned singing synthesis
- **Plachtaa Seed-VC (44.1kHz F0-Conditioned)**: Zero-shot realistic human singing voice conversion

Built automatically via GitHub Actions to `ghcr.io/jimmykim8/jpop-cover-runpod`.
