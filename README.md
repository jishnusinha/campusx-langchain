# CampusX LangChain Notes

Premium React documentation companion for the CampusX **Generative AI using LangChain** playlist, a **Python Refresher for AI Engineering** curriculum, a 28-chapter **Advanced RAG Engineering** curriculum, a 32-chapter **LangGraph Engineering** curriculum, and a 24-chapter **LangSmith & Advanced Agent Engineering** curriculum. The Python refresher starts with Lesson 1, Python Foundations for RAG Coding, for experienced JavaScript developers. Advanced RAG techniques are taught from scratch in Python and then mapped to industry libraries. LangGraph chapters 29–60 continue after that RAG course and include offline labs in `examples/langgraph`. Chapters 61–84 add observability, evaluation, integrations, memory and corrective RAG, with offline labs in `examples/langsmith`.

## Live site

**https://jishnusinha.github.io/campusx-langchain/**

### Enable GitHub Pages (one-time)

1. Open [Settings → Pages](https://github.com/jishnusinha/campusx-langchain/settings/pages)
2. Under **Build and deployment → Source**, choose **Deploy from a branch**
3. Branch: **gh-pages** / folder: **/ (root)** → Save

Pushing to `main` rebuilds and updates the site automatically.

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
