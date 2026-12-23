import { Link } from 'react-router-dom'
import { advancedNavItems, campusNavItems, langgraphNavItems, langsmithNavItems } from '../data/nav'
import { FlowDiagram } from '../components/Diagram'

const pathways = [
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
]

export default function Home() {
  return (
    <div>
      <section className="home-hero">
        <div className="doc-kicker">CampusX · Generative AI using LangChain</div>
        <h1>An AI engineer&apos;s notebook for LangChain.</h1>
        <p className="lead">
          A calm, complete study companion for the CampusX LangChain series. The notes keep the original
          teaching path, then continue through Advanced RAG, LangGraph, and LangSmith so you can learn
          the ideas slowly and revise them for interviews.
        </p>
        <div className="home-actions">
          <Link className="btn btn-primary" to="/introduction">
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
        </div>
      </section>

      <section className="section" id="pathways">
        <h2>Choose a learning path</h2>
        <p>
          Begin with the playlist foundations, then move into the later engineering curricula when the
          earlier ideas feel familiar.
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
          { label: 'Models & Prompts', tone: 'ink' },
          { label: 'Chains / LCEL', tone: 'accent' },
          { label: 'RAG Pipeline', tone: 'warm' },
          { label: 'Tools & Agents', tone: 'accent' },
          { label: 'Advanced RAG', tone: 'ink' },
          { label: 'LangGraph', tone: 'warm' },
          { label: 'LangSmith', tone: 'ink' },
        ]}
        caption="The playlist path, Advanced RAG, LangGraph, then LangSmith and advanced agent engineering"
      />

      <section className="section" id="roadmap">
        <h2>Learning roadmap</h2>
        <p>The four curricula are designed to be read in order, from first principles to production systems.</p>
        <div className="roadmap">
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
    </div>
  )
}
