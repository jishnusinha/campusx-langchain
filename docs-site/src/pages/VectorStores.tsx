import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'motivation', label: 'Why vectors?' },
  { id: 'features', label: 'Core features' },
  { id: 'store-vs-db', label: 'Store vs database' },
  { id: 'langchain', label: 'LangChain wrappers' },
  { id: 'chroma', label: 'Chroma demo' },
  { id: 'operations', label: 'CRUD & search' },
]

export default function VectorStores() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Video 12 · RAG Pipeline"
        title="Vector Stores"
        subtitle="Keyword metadata fails for semantic tasks—two dramas share a director but not a plot. Vector stores keep embedding vectors and metadata so you can retrieve by meaning, fast, at scale."
        toc={toc}
      />

      <Section id="motivation" title="From keywords to semantic similarity">
        <p>
          Imagine a movie recommender. Matching on director, actor, and genre yields{' '}
          <strong>false positives</strong> (same star, different story) and{' '}
          <strong>false negatives</strong> (similar plots, no shared credits). The fix is to embed plot
          summaries into vectors and rank by cosine similarity—angle in high-dimensional space, not string
          overlap.
        </p>
        <p>At scale you face three engineering problems:</p>
        <ol>
          <li>Generate embeddings for millions of items.</li>
          <li>Store vectors—relational OLTP databases are not built for similarity math.</li>
          <li>
            Search faster than O(n) linear scan across every vector (indexing, ANN algorithms).
          </li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: 'Text chunk', tone: 'ink' },
            { label: 'Embedding model', tone: 'default' },
            { label: 'Vector + metadata', tone: 'accent' },
            { label: 'Similarity query', tone: 'warm' },
          ]}
          caption="Store once; query by nearest neighbors in embedding space"
        />
      </Section>

      <Section id="features" title="What a vector store provides">
        <FeatureGrid
          items={[
            {
              title: 'Storage',
              body: 'Vectors plus metadata—in-memory for prototypes, on-disk or hosted for persistence.',
            },
            {
              title: 'Similarity search',
              body: 'Given a query embedding, return the top-k closest stored vectors.',
            },
            {
              title: 'Indexing',
              body: 'Clustering or approximate nearest neighbor (ANN) cuts comparisons from millions to thousands.',
            },
            {
              title: 'CRUD',
              body: 'Add, read, update, and delete vectors as your knowledge base changes.',
            },
          ]}
        />
        <p>
          Common use cases: semantic search, RAG, recommenders, and multimodal search (image/audio
          embeddings in the same pattern).
        </p>
      </Section>

      <Section id="store-vs-db" title="Vector store vs vector database">
        <table className="compare-table">
          <thead>
            <tr>
              <th></th>
              <th>Vector store</th>
              <th>Vector database</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Focus</td>
              <td>Embed + search (e.g. FAISS, local Chroma)</td>
              <td>Store + enterprise DB features</td>
            </tr>
            <tr>
              <td>Scale</td>
              <td>Prototypes & small/medium apps</td>
              <td>Distributed, durable, RBAC (Milvus, Qdrant, Weaviate, Pinecone)</td>
            </tr>
            <tr>
              <td>Rule of thumb</td>
              <td colSpan={2}>Every vector database is a vector store; not every vector store is a full database.</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="langchain" title="Vector stores in LangChain">
        <p>
          LangChain wraps FAISS, Chroma, Pinecone, Qdrant, Weaviate, and others behind a familiar API:
        </p>
        <ul>
          <li>
            <code>from_documents</code> / <code>from_texts</code> — bulk ingest with auto-embedding
          </li>
          <li>
            <code>add_documents</code> / <code>add_texts</code> — incremental ingest
          </li>
          <li>
            <code>similarity_search</code>, <code>similarity_search_with_score</code> — retrieval
          </li>
          <li>Metadata filters on queries where the backend supports them</li>
        </ul>
        <Callout type="tip">
          Swapping FAISS for Pinecone in a well-factored app is mostly constructor and env-var changes—the
          retrieval interface stays the same.
        </Callout>
      </Section>

      <Section id="chroma" title="Chroma walkthrough (IPL players)">
        <p>
          <strong>Chroma</strong> is open source, lightweight, and great for local dev. Data can persist in
          SQLite (<code>chroma.sqlite3</code>). Hierarchy: tenant → database → collection (like a table) →
          document records (vector + metadata).
        </p>
        <CodeBlock
          title="Five players, metadata, persist"
          code={`from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

doc1 = Document(
    page_content=(
        "Virat Kohli is one of the most successful and consistent batsmen in modern cricket."
    ),
    metadata={"team": "Royal Challengers Bangalore"},
)
doc2 = Document(
    page_content="Rohit Sharma is known for his elegant batting and leadership as captain.",
    metadata={"team": "Mumbai Indians"},
)
# ... doc3 MS Dhoni, doc4 Jasprit Bumrah, doc5 Ravindra Jadeja

docs = [doc1, doc2]  # extend with all five

vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="my_chroma_db",
    collection_name="ipl_sample",
)

vector_store.add_documents(docs)`}
        />
      </Section>

      <Section id="operations" title="Search, scores, filters, updates">
        <CodeBlock
          title="Query patterns"
          code={`# Top-k semantic search
hits = vector_store.similarity_search(
    query="Who among these are a bowler?",
    k=2,
)

# Distance scores (implementation-specific; lower often means closer)
hits_scored = vector_store.similarity_search_with_score(
    query="Who among these are a bowler?",
    k=2,
)

# Metadata filter (when supported)
chennai = vector_store.similarity_search(
    query="leadership and finishing",
    k=3,
    filter={"team": "Chennai Super Kings"},
)

# Inspect stored data
vector_store.get(include=["embeddings", "documents", "metadatas"])

# Update / delete by id after add_documents returns ids
# vector_store.update_document(document_id="...", document=updated_doc)
# vector_store.delete(ids=["..."])`}
        />
        <Callout type="info">
          The playlist notebook demos this flow in Google Colab; pair it with an embeddings crash course if
          you want intuition for dimensions and cosine distance.
        </Callout>
      </Section>

      <DocPager path="/vector-stores" />
    </article>
  )
}