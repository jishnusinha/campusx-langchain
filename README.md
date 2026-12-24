# CampusX LangChain Notes

Premium React documentation companion for the CampusX **Generative AI using LangChain** playlist, a 28-chapter **Advanced RAG Engineering** curriculum, a 32-chapter **LangGraph Engineering** curriculum, a 24-chapter **LangSmith & Advanced Agent Engineering** curriculum, and a seven-day **DSA with Python** module. Advanced RAG techniques are taught from scratch in Python and then mapped to industry libraries. LangGraph chapters 29–60 continue after that RAG course and include offline labs in `examples/langgraph`. Chapters 61–84 add observability, evaluation, integrations, memory and corrective RAG, with offline labs in `examples/langsmith`.

## Live site

**https://jishnusinha.github.io/campusx-langchain/**

### Enable GitHub Pages (one-time)

1. Open [Settings → Pages](https://github.com/jishnusinha/campusx-langchain/settings/pages)
2. Under **Build and deployment → Source**, choose **Deploy from a branch**
3. Branch: **gh-pages** / folder: **/ (root)** → Save

Pushing to `main` rebuilds and updates the site automatically.

## DSA with Python

Route: `/dsa-with-python`. Audience: an experienced JavaScript developer who knows basic Python syntax. Scope: seven days, 225 minutes per day, 28 interview problems and 14 AI exercises. Labs live in `examples/dsa-with-python`.

```powershell
cd examples/dsa-with-python
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_capstone.py
```

```bash
cd docs-site
npm run check:dsa
npm run check:docs
npm run build
```

## Local development

```bash
cd docs-site
npm install
npm run dev
```

## Build

```bash
cd docs-site
npm run build
```

Pushing to `main` deploys automatically via GitHub Actions.
