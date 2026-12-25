import { Link } from 'react-router-dom'
import { advancedNavItems, campusNavItems, langgraphNavItems, langsmithNavItems, lessonCounts, llmEvalsNavItems, pythonRefresherNavItems, syntaxGuideNavItems } from '../data/nav'
import { FlowDiagram } from '../components/Diagram'
import { llmEvalsChapterCount, llmEvalsPath, llmEvalsTitle } from '../lib/llmEvals'
import { pythonRefresherPath, pythonRefresherTitle } from '../lib/pythonRefresher'

const pathways = [
  {
    step: 'Start here',
    title: pythonRefresherTitle,
    body: 'Python collections, retrieval helpers, Top-K ranking and Reciprocal Rank Fusion for JavaScript developers preparing for RAG coding interviews.',
    to: pythonRefresherPath,
  },
  {
    step: 'Path 01',
    title: 'LangChain Foundations',
    body: 'Videos 1–18 of the CampusX playlist, from models and prompts through RAG, tools and agents.',
    to: '/introduction',
  },
  {
    step: 'Path 02',
    title: 'Advanced RAG Engineering',
    body: 'A 28-chapter module on indexing, hybrid retrieval, query transformation, evaluation and production RAG.',
    to: '/advanced-rag',
  },
  {
    step: 'Path 03',
    title: 'LangGraph Engineering',
    body: 'A 32-chapter module on stateful graphs, durable workflows, chat applications, tools and memory.',
    to: '/langgraph',
  },
  {
    step: 'Path 04',
    title: 'LangSmith & Advanced Agents',
    body: 'A 24-chapter module on tracing, evaluation, tool and MCP integrations, memory and corrective RAG.',
    to: '/langsmith',
  },
  {
    step: 'Path 05',
    title: llmEvalsTitle,
    body: `${llmEvalsChapterCount} chapters on evaluating models, RAG and agents, with release gates and production monitoring.`,
    to: llmEvalsPath,
  },
  {
    step: 'Reference',
    title: 'Syntax Guide',
    body: 'A searchable interview handbook of copyable Python, RAG, LangGraph, agent and evaluation patterns.',
    to: '/syntax-guide',
  },
]

export default function Home() {
  return (
    <div>
      <section className="home-hero">
        <div className="doc-kicker">CampusX · Generative AI using LangChain</div>
        <h1>An AI engineer&apos;s notebook for LangChain.</h1>
        <p className="lead">
          A calm, complete study companion for the CampusX LangChain series. Start with the Python
          refresher if you are coming from JavaScript, then follow the original teaching path through
          Advanced RAG, LangGraph, LangSmith and LLM Evaluation Engineering.
        </p>
        <div className="home-actions">
          <Link className="btn btn-primary" to={pythonRefresherPath}>
            Start with Python Refresher
          </Link>
          <Link className="btn btn-ghost" to="/introduction">
            Start with Introduction
          </Link>
          <Link className="btn btn-ghost" to="/rag">
            Jump to RAG
          </Link>
          <Link className="btn btn-ghost" to="/advanced-rag">
            Advanced RAG Engineering
          </Link>
          <Link className="btn btn-ghost" to="/langgraph">
            LangGraph Engineering
          </Link>
          <Link className="btn btn-ghost" to="/langsmith">
            LangSmith Engineering
          </Link>
          <Link className="btn btn-ghost" to={llmEvalsPath}>
            {llmEvalsTitle}
          </Link>
          <Link className="btn btn-ghost" to="/syntax-guide">
            Syntax Guide
          </Link>
        </div>
      </section>

      <section className="section" id="pathways">
        <h2>Choose a learning path</h2>
        <p>
          Begin with the Python refresher if the coding patterns are new, then continue through the
          playlist foundations and the later engineering curricula.
        </p>
        <div className="pathway-grid">
          {pathways.map((path) => (
            <Link key={path.to} to={path.to} className="pathway-card">
              <div className="step">{path.step}</div>
              <h3>{path.title}</h3>
              <p>{path.body}</p>
            </Link>
          ))}
        </div>
      </section>

      <FlowDiagram
        nodes={[
          { label: 'Python Refresher', tone: 'warm' },
          { label: 'Models & Prompts', tone: 'ink' },
          { label: 'Chains / LCEL', tone: 'accent' },
          { label: 'RAG Pipeline', tone: 'warm' },
          { label: 'Tools & Agents', tone: 'accent' },
          { label: 'Advanced RAG', tone: 'ink' },
          { label: 'LangGraph', tone: 'warm' },
          { label: 'LangSmith', tone: 'ink' },
          { label: 'LLM Evals', tone: 'accent' },
          { label: 'Syntax Guide', tone: 'warm' },
        ]}
        caption="From Python refresher and LangChain foundations to production LLM evaluation"
      />

      <section className="section" id="roadmap">
        <h2>Learning roadmap</h2>
        <p>
          {lessonCounts.total} lessons: {lessonCounts.foundations} foundation lessons and {lessonCounts.numberedChapters} numbered chapters,
          from first principles to production systems.
        </p>
        <div className="roadmap">
          <article className="roadmap-item">
            <div className="roadmap-index">0</div>
            <div>
              <h3>{pythonRefresherTitle}</h3>
              <p>Collections, retrieve, Top-K, lambda and Reciprocal Rank Fusion for RAG coding interviews.</p>
            </div>
          </article>
          <article className="roadmap-item">
            <div className="roadmap-index">1</div>
            <div>
              <h3>LangChain Foundations</h3>
              <p>Models, prompts, chains, retrieval, tools and agents from Videos 1–18.</p>
            </div>
          </article>
          <article className="roadmap-item">
            <div className="roadmap-index">2</div>
            <div>
              <h3>Advanced RAG Engineering</h3>
              <p>Indexing, hybrid retrieval, query transformation, intelligent RAG and production evaluation.</p>
            </div>
          </article>
          <article className="roadmap-item">
            <div className="roadmap-index">3</div>
            <div>
              <h3>LangGraph Engineering</h3>
              <p>State graphs, checkpoints, durable chat, tools, retrieval memory and a local capstone.</p>
            </div>
          </article>
          <article className="roadmap-item">
            <div className="roadmap-index">4</div>
            <div>
              <h3>LangSmith & Advanced Agent Engineering</h3>
              <p>Tracing, evaluation, integrations, memory, planning agents and corrective RAG.</p>
            </div>
          </article>
          <article className="roadmap-item">
            <div className="roadmap-index">5</div>
            <div>
              <h3>{llmEvalsTitle}</h3>
              <p>Evaluation datasets, model selection, RAG metrics, safety, release gates and agent experiments.</p>
            </div>
          </article>
          <article className="roadmap-item">
            <div className="roadmap-index">R</div>
            <div>
              <h3>Syntax Guide</h3>
              <p>Searchable interview patterns, copyable snippets and timed revision paths.</p>
            </div>
          </article>
        </div>
      </section>

      <section className="section" id="python-refresher">
        <h2>{pythonRefresherTitle}</h2>
        <p>
          A short revision path for experienced JavaScript developers. Lesson 1 covers the Python
          patterns used to filter, retrieve, rank and fuse documents before the later RAG courses.
        </p>
        <div className="topic-grid">
          {pythonRefresherNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">
                {item.id} · {item.video}
              </div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="curriculum">
        <h2>CampusX curriculum map</h2>
        <p>
          These pages follow Videos 1–18 of the CampusX playlist. Read in order for the first pass,
          or jump to any topic when you need a refresher before building.
        </p>
        <div className="topic-grid">
          {campusNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">
                {item.id} · {item.video}
              </div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="advanced-rag">
        <h2>Advanced RAG Engineering</h2>
        <p>
          After the CampusX RAG lessons, this independent 28-chapter module covers indexing,
          hybrid retrieval, query transformation, feedback-driven RAG, multimodal and SQL sources,
          evaluation, security and an enterprise capstone.
        </p>
        <div className="topic-grid">
          {advancedNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">
                {item.id} · {item.video}
              </div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="langgraph">
        <h2>LangGraph Engineering</h2>
        <p>
          After Advanced RAG, this 32-chapter module teaches stateful graphs, durable human workflows,
          chat applications, tools, retrieval memory, testing and a local handbook capstone.
        </p>
        <div className="topic-grid">
          {langgraphNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">
                {item.id} · {item.video}
              </div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="langsmith">
        <h2>LangSmith & Advanced Agent Engineering</h2>
        <p>
          After LangGraph, this 24-chapter module teaches tracing, evaluation, tool and MCP
          integrations, memory, planning agents and corrective RAG. Default labs stay offline.
        </p>
        <div className="topic-grid">
          {langsmithNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">
                {item.id} · {item.video}
              </div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="llm-evals">
        <h2>{llmEvalsTitle}</h2>
        <p>
          After LangSmith, this {llmEvalsChapterCount}-chapter course turns model and application evaluation into
          reproducible tests, release gates and production monitoring.
        </p>
        <div className="topic-grid">
          {llmEvalsNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">{item.id} · {item.video}</div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="syntax-guide">
        <h2>Syntax Guide — AI Engineering Interview Handbook</h2>
        <p>
          After the numbered lessons, use this reference to find a pattern quickly, copy a verified
          snippet, and practice interview coding challenges.
        </p>
        <div className="topic-grid">
          {syntaxGuideNavItems.map((item) => (
            <Link key={item.path} to={item.path} className="topic-card">
              <div className="num">
                {item.id} · {item.video}
              </div>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
            </Link>
          ))}
        </div>
      </section>
    </div>
  )
}
