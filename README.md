# AI & ML Engineering Portfolio

**Yousuf Middya** · Machine learning, model evaluation and backend systems

Advanced AI, machine learning, MLOps, and software engineering projects with reproducible experiments, interactive demos, and automated testing.

## [InkShift](InkShift/) · Can a monitoring dashboard miss a failure?

A simulated label-code error dropped measured accuracy from **95.3% to 77.2%** on 360 held-out digits. Mean confidence stayed at **94.2%**. The classifier made exactly the same predictions in both runs.

Compare the label error with a simulated scanner shift. See which signals change before ground truth arrives, then adjust the confidence threshold to trade off review volume and accepted errors.

**Tools** · Python, scikit-learn, FastAPI, JavaScript

[Experiment and setup](InkShift/README.md) · [Benchmark results](InkShift/docs/results.csv) · [Tests](InkShift/tests/)

### Try the demo offline

Download [the portfolio ZIP](https://github.com/Yousuf64-boop/AI-ML-Engineering-Portfolio/archive/refs/heads/main.zip), extract it and open `InkShift/docs/index.html` in a browser. No installation is needed. Select **Labels delayed**, switch between **Clean batch** and **Swapped labels**, then reveal the labels.
