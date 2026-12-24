import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'The meaning catalog' },
  { id: 'naive', label: 'Keyword search fails' },
  { id: 'motivation', label: 'Why vectors?' },
  { id: 'features', label: 'Core features' },
  { id: 'store-vs-db', label: 'Store vs database' },
  { id: 'langchain', label: 'LangChain wrappers' },
  { id: 'chroma', label: 'Chroma demo' },
  { id: 'operations', label: 'CRUD & search' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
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

      <Section id="story" title="Story: a catalog that files by meaning">
        <p>
          You now have chunks: short Documents with text and metadata. A user asks, &quot;Who among
          these players is a bowler?&quot; None of the stored bios has to contain the word
          &quot;bowler&quot; in the same way the user typed the question. A keyword index looks for
          matching strings. A <strong>vector store</strong> looks for nearby meanings.
        </p>
        <p>
          Think of a librarian who no longer files cards only under exact titles. Each card is first
          turned into a list of numbers that captures topic, role, and tone. When a question arrives,
          the librarian turns the question into the same kind of list and pulls the cards whose
          numbers sit closest.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Chunk text', tone: 'ink' },
            { label: 'Embed', tone: 'accent' },
            { label: 'Store vector', tone: 'default' },
            { label: 'Nearest neighbors', tone: 'warm' },
          ]}
          caption="Indexing writes vectors once. Querying compares a new question vector to those stored vectors."
        />
      </Section>

      <Section id="naive" title="Naive failure: search by keywords and shared credits">
        <p>
          Suppose you store five IPL player bios and search with ordinary keyword matching.
        </p>
        <ul>
          <li>
            Query: <code>bowler</code>. If Bumrah&apos;s bio says &quot;fast bowler&quot; you get a
            hit. If another bio says &quot;death-over specialist&quot; and never uses the word
            &quot;bowler&quot;, keyword search can miss it.
          </li>
          <li>
            Query: <code>captain</code>. Rohit and Dhoni both match. Virat may also match if the bio
            mentions leading a side. The user who wanted finishing skill still has to read every hit.
          </li>
          <li>
            Movie version of the same bug: two dramas share a director, so a metadata filter returns
            both, even when the plots have nothing in common.
          </li>
        </ul>
        <Callout type="warn" title="The real failure mode">
          Keyword search rewards shared spelling. Semantic tasks need shared meaning. Two sentences
          can use different words and still answer the same question. Vector stores exist so
          retrieval can rank by that meaning.
        </Callout>
        <p>
          A second naive approach is to keep vectors in a plain Python list and scan every item on
          every query. That works for five players. It collapses when the corpus grows to millions of
          chunks, because each query would compare against every stored vector.
        </p>
      </Section>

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
        <Callout type="concept" title="Intuition: cosine similarity">
          Each embedding is an arrow in a high-dimensional space. Cosine similarity asks how aligned
          two arrows are. A score near 1 means the texts point the same way in meaning. A score near
          0 means they are unrelated. Some stores report distance instead, where a smaller number
          means closer.
        </Callout>
        <p>
          You already saw a tiny version of this math in the Models lesson: embed player bios, embed
          the query, compute cosine similarity, and pick the best match. A vector store industrializes
          that loop. It stores the vectors, keeps the original text and metadata beside them, and
          finds neighbors without you writing the scan by hand.
        </p>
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
        <h3>What is stored for each chunk?</h3>
        <p>A typical record has four parts:</p>
        <ol>
          <li>
            <strong>id</strong> — a unique key so you can update or delete later.
          </li>
          <li>
            <strong>embedding</strong> — the vector, for example 1536 floats from an OpenAI embedding
            model.
          </li>
          <li>
            <strong>document / page_content</strong> — the original text you will later show the LLM.
          </li>
          <li>
            <strong>metadata</strong> — team name, source path, page number, and any filter fields.
          </li>
        </ol>
        <p>
          Search uses the embedding. The answer uses the document text. Filters use metadata. If you
          store only vectors, you can find neighbors and still have nothing readable to put in the
          prompt.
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
        <p>
          For this lesson, local Chroma is enough. You can persist a collection to disk, run
          similarity search, and inspect records. When the app needs authentication, replication, or
          multi-tenant isolation, you graduate to a vector database without changing the RAG idea.
        </p>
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
        <h3>What happens inside from_documents?</h3>
        <FlowDiagram
          nodes={[
            { label: 'list[Document]', tone: 'ink' },
            { label: 'embed_documents', tone: 'accent' },
            { label: 'write collection', tone: 'default' },
            { label: 'searchable store', tone: 'warm' },
          ]}
          caption="from_documents embeds every page_content, then stores vector + text + metadata"
        />
        <ol>
          <li>Read <code>page_content</code> from each Document.</li>
          <li>
            Call the embedding model once per text, or in a batch, to get one vector per Document.
          </li>
          <li>Write id, vector, text, and metadata into the collection.</li>
          <li>
            Later, <code>similarity_search</code> embeds the query with the <em>same</em> model and
            returns the closest Documents.
          </li>
        </ol>
        <Callout type="mistake" title="Same model at index time and query time">
          If you index with one embedding model and query with another, the vectors live in different
          spaces. Neighbor search becomes meaningless. Keep the embedding function identical.
        </Callout>
      </Section>

      <Section id="chroma" title="Chroma walkthrough (IPL players)">
        <p>
          <strong>Chroma</strong> is open source, lightweight, and great for local dev. Data can persist in
          SQLite (<code>chroma.sqlite3</code>). Hierarchy: tenant → database → collection (like a table) →
          document records (vector + metadata).
        </p>
        <DiagramFrame caption="Chroma nesting, from account down to one stored player bio">
          <FlowDiagram
            nodes={[
              { label: 'Tenant', tone: 'ink' },
              { label: 'Database', tone: 'default' },
              { label: 'Collection', tone: 'accent' },
              { label: 'Records', tone: 'warm' },
            ]}
          />
        </DiagramFrame>
        <p>
          The CampusX demo stores five IPL player Documents. Each Document has a short bio in{' '}
          <code>page_content</code> and a <code>team</code> field in metadata. The original lesson
          included all five players; the full set is below so the bowler query has a real target.
        </p>
        <CodeBlock
          title="Five players, metadata, persist"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-chroma langchain-core
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import OpenAIEmbeddings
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
doc3 = Document(
    page_content=(
        "MS Dhoni, famously known as Captain Cool, has led the Chennai Super Kings "
        "to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary."
    ),
    metadata={"team": "Chennai Super Kings"},
)
doc4 = Document(
    page_content=(
        "Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. "
        "Playing for Mumbai Indians, he is known for his yorkers and death-over expertise."
    ),
    metadata={"team": "Mumbai Indians"},
)
doc5 = Document(
    page_content=(
        "Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. "
        "Representing Chennai Super Kings, his fielding skills are also exceptional."
    ),
    metadata={"team": "Chennai Super Kings"},
)

docs = [doc1, doc2, doc3, doc4, doc5]

vector_store = Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory="my_chroma_db",
    collection_name="ipl_sample",
)

vector_store.add_documents(docs)`}
          classification="Standalone — API Required"
        />
        <h3>Parameter rationale for the Chroma constructor</h3>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Role</th>
              <th>Why it matters</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <code>embedding_function</code>
              </td>
              <td>Turns text into vectors</td>
              <td>Must be the same model you will use for queries.</td>
            </tr>
            <tr>
              <td>
                <code>persist_directory</code>
              </td>
              <td>Folder for on-disk storage</td>
              <td>
                Without it, a process restart can lose the in-memory collection. With it, Chroma can
                write <code>chroma.sqlite3</code> and related files.
              </td>
            </tr>
            <tr>
              <td>
                <code>collection_name</code>
              </td>
              <td>Named table of records</td>
              <td>
                Lets one database hold separate corpora, such as <code>ipl_sample</code> versus a
                curriculum index.
              </td>
            </tr>
          </tbody>
        </table>
        <p>
          After <code>add_documents(docs)</code>, the collection holds five records. You can reopen
          the same <code>persist_directory</code> later and search without re-embedding, as long as
          you pass the same embedding function and collection name.
        </p>
      </Section>

      <Section id="operations" title="Search, scores, filters, updates">
        <CodeBlock
          title="Query patterns"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

# Top-k semantic search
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
          classification="Continuation"
        />
        <h3>Parameter rationale: k</h3>
        <p>
          <code>k</code> is how many nearest Documents to return. <code>k=2</code> on a five-player
          toy collection is enough to see whether Bumrah and Jadeja surface for a bowler question.{' '}
          <code>k=1</code> is brittle: one noisy neighbor hides the rest. Very large <code>k</code>{' '}
          floods the later prompt with weakly related text. In RAG, people often start with{' '}
          <code>k</code> between 3 and 5, then tune.
        </p>
        <h3>How to read similarity scores</h3>
        <p>
          <code>similarity_search</code> returns Documents only.{' '}
          <code>similarity_search_with_score</code> returns pairs of <code>(Document, score)</code>.
          On many Chroma setups the score is a <strong>distance</strong>: lower means closer. Do not
          assume every backend uses the same scale. Print a few scores, then compare ranks rather
          than memorizing a universal threshold.
        </p>
        <CodeBlock
          title="Print Documents with scores"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

for doc, score in hits_scored:
    print(round(score, 4), doc.metadata["team"], doc.page_content)`}
          classification="Continuation"
        />
        <p>
          A plausible teaching outcome for the bowler query is that Bumrah ranks first, Jadeja ranks
          nearby because he &quot;contributes with both bat and ball,&quot; and pure batting bios sit
          farther away. Exact numeric scores change with the embedding model. The ranking is the
          lesson.
        </p>
        <h3>Filters, updates, deletes</h3>
        <ul>
          <li>
            <code>{'filter={"team": "Chennai Super Kings"}'}</code> restricts neighbors to
            CSK records before ranking by meaning. That is how &quot;leadership and finishing&quot;
            can prefer Dhoni over a Mumbai captain.
          </li>
          <li>
            <code>get(...)</code> lets you inspect ids, texts, metadata, and optionally embeddings.
            Use it when search results look wrong.
          </li>
          <li>
            Update and delete need ids. Capture the ids returned by <code>add_documents</code>, or
            read them from <code>get()</code>.
          </li>
        </ul>
        <Callout type="info">
          The playlist notebook demos this flow in Google Colab; pair it with an embeddings crash course if
          you want intuition for dimensions and cosine distance.
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry run: five bios, one bowler question">
        <p>Walk the IPL demo as a sequence of objects in memory.</p>
        <ol>
          <li>
            <strong>Documents exist.</strong> <code>docs</code> is a list of five Documents. No
            vectors yet.
          </li>
          <li>
            <strong>add_documents.</strong> Chroma calls the embedding function on each{' '}
            <code>page_content</code>. Five vectors are written, each beside its bio and team.
          </li>
          <li>
            <strong>Query arrives.</strong> <code>&quot;Who among these are a bowler?&quot;</code> is
            embedded with the same model, producing one query vector.
          </li>
          <li>
            <strong>Neighbor search.</strong> The store compares the query vector to the five stored
            vectors and keeps the top <code>k=2</code>.
          </li>
          <li>
            <strong>Readable hits.</strong> The store returns the original Documents, not the raw
            floats. You print <code>page_content</code> and <code>metadata</code>.
          </li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: '5 Documents', tone: 'ink' },
            { label: '5 embeddings', tone: 'accent' },
            { label: 'Query embedding', tone: 'default' },
            { label: 'Top-k Documents', tone: 'warm' },
          ]}
          caption="Indexing writes five vectors. Search embeds the question and returns the closest bios."
        />
        <p>Illustrative ranking for the bowler query (order matters more than the invented scores):</p>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Player</th>
              <th>Why the meaning is close</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1</td>
              <td>Jasprit Bumrah</td>
              <td>The bio explicitly describes a fast bowler, yorkers, and death overs.</td>
            </tr>
            <tr>
              <td>2</td>
              <td>Ravindra Jadeja</td>
              <td>The bio says he contributes with both bat and ball, so bowling is part of the meaning.</td>
            </tr>
            <tr>
              <td>farther</td>
              <td>Kohli, Rohit, Dhoni</td>
              <td>These bios emphasize batting, captaincy, or finishing rather than bowling.</td>
            </tr>
          </tbody>
        </table>
        <Callout type="note" title="Scores are model-specific">
          Treat any printed distance as a local clue for this embedding model and this Chroma
          version. Re-run the notebook and compare ranks on your machine. Do not copy a score
          threshold from a blog post into production.
        </Callout>
        <p>
          Now repeat with the metadata filter. The query &quot;leadership and finishing&quot; with{' '}
          <code>{'filter={"team": "Chennai Super Kings"}'}</code> can only return Dhoni
          or Jadeja, because Kohli, Rohit, and Bumrah fail the team check before ranking.
        </p>
      </Section>

      <Section id="misconceptions" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;A vector store understands cricket.&quot;</strong> It stores vectors from an
            embedding model. The model supplies the meaning; the store supplies persistence and
            neighbor search.
          </li>
          <li>
            <strong>&quot;Higher score always means better.&quot;</strong> Some APIs return similarity
            (higher is better). Chroma often returns distance (lower is closer). Read the method you
            called.
          </li>
          <li>
            <strong>&quot;Metadata replaces embeddings.&quot;</strong> Team filters narrow the
            candidate set. Similarity still ranks inside that set.
          </li>
          <li>
            <strong>&quot;I can change embedding models without reindexing.&quot;</strong> Old vectors
            and new query vectors would be incomparable. Re-embed the corpus.
          </li>
          <li>
            <strong>&quot;FAISS and Pinecone need different RAG designs.&quot;</strong> The LangChain
            wrapper keeps ingest and search methods familiar. Operations and hosting change more than
            the application logic.
          </li>
        </ul>
      </Section>

      <Section id="troubleshooting" title="Troubleshooting">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Symptom</th>
              <th>Likely cause</th>
              <th>What to try</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Search returns unrelated players</td>
              <td>Wrong embedding model, empty bios, or <code>k</code> too large</td>
              <td>
                Print stored documents with <code>get()</code>. Confirm the query text. Lower{' '}
                <code>k</code>.
              </td>
            </tr>
            <tr>
              <td>Empty collection after restart</td>
              <td>
                No <code>persist_directory</code>, or a different working directory
              </td>
              <td>Use an absolute persist path and the same collection name when reopening.</td>
            </tr>
            <tr>
              <td>Dimension mismatch errors</td>
              <td>Collection was built with a different embedding size</td>
              <td>Delete or rename the collection and re-ingest with one embedding model.</td>
            </tr>
            <tr>
              <td>Filter returns nothing</td>
              <td>Metadata key or value does not match exactly</td>
              <td>
                Print <code>metadatas</code>. Team strings must match, including spelling.
              </td>
            </tr>
            <tr>
              <td>API key errors during ingest</td>
              <td>
                <code>OpenAIEmbeddings()</code> cannot authenticate
              </td>
              <td>
                Load <code>.env</code> and confirm <code>OPENAI_API_KEY</code> before{' '}
                <code>add_documents</code>.
              </td>
            </tr>
            <tr>
              <td>Update/delete does nothing</td>
              <td>Wrong or missing ids</td>
              <td>
                Capture ids from <code>add_documents</code> or <code>get()</code> before mutating.
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Ingest all five players">
          Build the five Documents, add them to a persisted Chroma collection named{' '}
          <code>ipl_sample</code>, and print how many records <code>get()</code> returns.
        </Callout>
        <Callout type="info" title="Solution 1">
          After <code>add_documents</code> with all five bios, <code>get()</code> should show five
          documents and five metadata dicts. If you see two, the list still contains only{' '}
          <code>doc1</code> and <code>doc2</code>.
        </Callout>

        <Callout type="exercise" title="Exercise 2 — Bowler query with scores">
          Run <code>similarity_search_with_score</code> for{' '}
          <code>&quot;Who among these are a bowler?&quot;</code> with <code>k=2</code>. Print each
          score, team, and bio. Who ranked first on your machine?
        </Callout>
        <Callout type="info" title="Solution 2">
          Bumrah should rank at or near the top because his bio is about fast bowling. Jadeja is a
          reasonable second neighbor. Write down the scores your model produced; they are evidence
          for ranking, not universal constants.
        </Callout>

        <Callout type="exercise" title="Exercise 3 — Filter then search">
          Search for <code>&quot;leadership and finishing&quot;</code> with <code>k=3</code> and{' '}
          <code>{'filter={"team": "Chennai Super Kings"}'}</code>. Which players are
          eligible before similarity ranking?
        </Callout>
        <Callout type="info" title="Solution 3">
          Only Dhoni and Jadeja have CSK metadata. The filter removes RCB and MI records first. Among
          the remaining bios, Dhoni&apos;s finishing and leadership language should rank strongly.
        </Callout>

        <Callout type="exercise" title="Exercise 4 — Explain k">
          What goes wrong if you set <code>k=5</code> on this five-player collection and then paste
          every hit into an LLM prompt? What goes wrong if you set <code>k=1</code> and the top hit
          is slightly off?
        </Callout>
        <Callout type="info" title="Solution 4">
          <code>k=5</code> returns the entire collection, so retrieval no longer selects. The prompt
          fills with weakly related bios. <code>k=1</code> has no backup if the nearest neighbor is
          imperfect. A small <code>k</code> greater than 1 gives the LLM a short, relevant set.
        </Callout>
      </Section>

      <DocPager path="/vector-stores" />
    </article>
  )
}
