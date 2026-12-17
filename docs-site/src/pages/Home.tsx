import { Link } from 'react-router-dom'
import { navItems } from '../data/nav'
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
        </div>
      </section>

      <FlowDiagram
        nodes={[
          { label: 'Models & Prompts', tone: 'ink' },
          { label: 'Chains / LCEL', tone: 'accent' },
          { label: 'RAG Pipeline', tone: 'warm' },
          { label: 'Tools & Agents', tone: 'accent' },
        ]}
        caption="The playlist path: foundations → orchestration → retrieval → agency"
      />

      <section className="section" id="curriculum">
        <h2>Full curriculum map</h2>
        <p>
          These pages follow Videos 1–18 of the CampusX playlist. Read in order for the first pass,
          or jump to any topic when you need a refresher before building.
        </p>
        <div className="topic-grid">
          {navItems.map((item) => (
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
