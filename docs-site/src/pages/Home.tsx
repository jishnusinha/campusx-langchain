import { Link } from 'react-router-dom'
import { advancedNavItems, campusNavItems, langgraphNavItems } from '../data/nav'
import { FlowDiagram } from '../components/Diagram'

export default function Home() {
  return (
    <div>
      <section className="home-hero">
        <div className="doc-kicker">CampusX · Generative AI using LangChain</div>
        <h1>Learn LangChain the way the playlist teaches it — clearly, deeply, visually.</h1>
        <p className="lead">
          A premium companion documentation for the CampusX LangChain series. Every major idea from
          the notes is rewritten with patient explanations, production-minded code snippets, and
          diagrams so beginners can follow and interview candidates can revise fast.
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
        ]}
        caption="The playlist path, the 28-chapter Advanced RAG curriculum, then LangGraph Engineering"
      />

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
    </div>
  )
}
