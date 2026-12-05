# Contributing

Thanks for helping! A few simple rules:

1. Open an issue first for big changes.
2. `pip install -e ".[dev,rapidocr]"` and make sure `pytest` passes.
3. Add a test for new behaviour. **Use synthetic images only.** Never commit real documents or photos of people's papers.
4. Keep detectors conservative: when in doubt, report "needs review" instead of guessing.
