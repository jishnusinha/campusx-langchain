import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'The research assistant' },
  { id: 'naive', label: 'Naive retrieval fails' },
  { id: 'definition', label: 'What is a retriever?' },
  { id: 'taxonomy', label: 'Two axes' },
  { id: 'wikipedia', label: 'WikipediaRetriever' },
  { id: 'vector', label: 'VectorStoreRetriever' },
  { id: 'mmr', label: 'MMR' },
  { id: 'multi-query', label: 'MultiQueryRetriever' },
  { id: 'compression', label: 'Contextual compression' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'more', label: 'Other retrievers' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function Retrievers() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Video 13 · RAG Pipeline"
        title="Retrievers"
        subtitle="Retrievers close the RAG loop: given a user question, they fetch relevant Documents from a vector store, API, or encyclopedia. Every retriever is a Runnable—so you plug retrieval directly into LCEL with prompt | model chains."
        toc={toc}
      />

      <Section id="story" title="Story: the assistant who fetches only the useful pages">
        <p>
          Indexing is finished. Documents were loaded, split, embedded, and stored. A student now
          types a question. Someone still has to walk into the stacks and bring back the few pages
          that can answer it. That someone is the <strong>retriever</strong>.
        </p>
        <p>
          A good retriever is picky. It returns a short list of Documents, with metadata intact, so
          the LLM can answer from evidence. A weak retriever returns the whole library, three copies
          of the same paragraph, or a chunk that talks about photosynthesis and the Grand Canyon in
          one breath.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'User question', tone: 'ink' },
            { label: 'Retriever', tone: 'accent' },
            { label: 'Relevant Documents', tone: 'default' },
            { label: 'Grounded answer', tone: 'warm' },
          ]}
          caption="Retrieval is the query-time half of RAG. Indexing already happened offline."
        />
      </Section>

      <Section id="naive" title="Naive failure: keyword search, then dump everything">
        <p>Two naive habits show up as soon as a vector store exists.</p>
        <ol>
          <li>
            <strong>Keyword search on the raw corpus.</strong> The question &quot;How can I stay
            healthy?&quot; may match a solar-panel article that talks about &quot;energy.&quot; Shared
            spelling is treated as shared meaning.
          </li>
          <li>
            <strong>Always return the top similar chunks, even when they repeat.</strong> Ask about
            climate and receive three near-duplicate passages on Arctic ice. The prompt fills up, and
            other useful angles never arrive.
          </li>
        </ol>
        <Callout type="warn" title="The real failure mode">
          Retrieval quality is not &quot;did the store return something?&quot; It is &quot;did the
          LLM receive the right evidence, in a usable size, without drowning in duplicates?&quot;
          Retrievers exist to rank, diversify, rewrite, and compress that evidence.
        </Callout>
        <p>
          You could call <code>similarity_search</code> yourself and paste strings into a prompt.
          That works in a notebook. It becomes awkward when you want MMR, multi-query rewriting, or
          an LCEL chain. The retriever interface is the stable socket those strategies plug into.
        </p>
      </Section>

      <Section id="definition" title="Retrievers complete the RAG stack">
        <p>
          You have loaders, splitters, and a vector index. A <strong>retriever</strong> answers:{' '}
          <em>which chunks should we show the LLM for this query?</em> It returns{' '}
          <code>list[Document]</code>, not raw strings, preserving metadata for citations.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'User query', tone: 'ink' },
            { label: 'Retriever.invoke', tone: 'accent' },
            { label: 'Documents', tone: 'default' },
            { label: 'LLM answer', tone: 'warm' },
          ]}
          caption="Retrievers are Runnable—use retriever | prompt | model in one chain"
        />
        <Callout type="info">
          Loaders <strong>ingest everything</strong> from a source. Retrievers <strong>rank and select</strong>{' '}
          against a query—that search logic is what makes them retrievers, not loaders.
        </Callout>
        <Callout type="concept" title="Intuition">
          A loader is a photocopier. A retriever is a research assistant. The photocopier copies
          every page you hand it. The assistant reads the question first, then brings back only the
          pages that help.
        </Callout>
        <h3>The operation you will call</h3>
        <p>
          Modern LangChain retrievers are Runnables. The main method is{' '}
          <code>retriever.invoke(query)</code>. The input is usually a string. The output is a list
          of Documents. Because the interface matches prompts and models, you can write{' '}
          <code>retriever | format_docs | prompt | model</code> later.
        </p>
        <CodeBlock
          title="Inspect what a retriever returns"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

docs = retriever.invoke("What is Chroma used for?")
print(type(docs), len(docs))
for doc in docs:
    print(doc.metadata)
    print(doc.page_content[:200])
    print("---")`}
          classification="Continuation"
        />
      </Section>

      <Section id="taxonomy" title="Two ways to categorize retrievers">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Axis</th>
              <th>Question</th>
              <th>Examples</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Data source</td>
              <td>Where is knowledge stored?</td>
              <td>
                <code>WikipediaRetriever</code>, <code>VectorStoreRetriever</code>, Arxiv
              </td>
            </tr>
            <tr>
              <td>Search strategy</td>
              <td>How are candidates ranked or refined?</td>
              <td>MMR, Multi-Query, contextual compression</td>
            </tr>
          </tbody>
        </table>
        <p>
          Use the table as a design checklist. First choose where the knowledge lives: your Chroma
          collection, Wikipedia, arXiv, or another API. Then choose how candidates are refined. MMR
          fights redundancy. Multi-query fights vague wording. Compression fights bloated chunks.
        </p>
      </Section>

      <Section id="wikipedia" title="WikipediaRetriever">
        <p>
          Hits the Wikipedia API with keyword search and returns the top articles as Documents—great for
          demos without managing your own index.
        </p>
        <CodeBlock
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2, lang="en")
docs = retriever.invoke(
    "the geopolitical history of india and pakistan from the 20th century"
)
for i, doc in enumerate(docs):
    print(f"--- Result {i + 1} ---")
    print(doc.page_content[:500])`}
          classification="Standalone — Offline"
        />
        <h3>Parameter rationale</h3>
        <ul>
          <li>
            <code>top_k_results=2</code> asks Wikipedia for two articles. Raise it if the topic is
            broad; keep it small while you are learning, so you can read every hit.
          </li>
          <li>
            <code>lang=&quot;en&quot;</code> selects the English Wikipedia. A different language code
            searches a different encyclopedia.
          </li>
        </ul>
        <p>
          After <code>invoke</code>, <code>docs</code> is a list of Documents. Each{' '}
          <code>page_content</code> is article text, often long. Metadata typically includes the
          page title and source URL. This retriever does not use your local vector store. It is a
          live API search wrapped in the same Runnable interface.
        </p>
        <Callout type="note" title="WikipediaRetriever is still keyword-oriented">
          It is convenient, and it is not semantic search over your private corpus. Use it to learn
          the retriever interface. Use <code>VectorStoreRetriever</code> when answers must come from
          your own indexed Documents.
        </Callout>
      </Section>

      <Section id="vector" title="VectorStoreRetriever">
        <p>
          The most common pattern in production: embed your corpus in Chroma, FAISS, or similar, then call{' '}
          <code>vectorstore.as_retriever()</code>. It wraps similarity search as a Runnable.
        </p>
        <p>
          You <em>could</em> call <code>similarity_search</code> directly—but the retriever interface unlocks{' '}
          <code>search_type</code> strategies (MMR, etc.) and drops cleanly into LCEL.
        </p>
        <CodeBlock
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-chroma langchain-openai

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(),
    collection_name="my_collection",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
results = retriever.invoke("What is Chroma used for?")`}
          classification="Continuation"
        />
        <FlowDiagram
          nodes={[
            { label: 'Query string', tone: 'ink' },
            { label: 'Embed query', tone: 'accent' },
            { label: 'Top-k search', tone: 'default' },
            { label: 'list[Document]', tone: 'warm' },
          ]}
          caption="as_retriever() hides embedding + similarity_search behind invoke()"
        />
        <h3>Parameter rationale: k</h3>
        <p>
          <code>{'search_kwargs={"k": 4}'}</code> means &quot;return four Documents.&quot; The
          default similarity retriever ranks by closeness to the query embedding and stops at{' '}
          <code>k</code>.
        </p>
        <ul>
          <li>
            <code>k=1</code> is easy to read and fragile if the nearest chunk is incomplete.
          </li>
          <li>
            <code>k=4</code> is a common RAG starting point: enough evidence, still small enough for
            a prompt.
          </li>
          <li>
            Large <code>k</code> raises recall and also raises noise, token cost, and the chance that
            the LLM mixes unrelated passages.
          </li>
        </ul>
        <p>
          After <code>invoke</code>, print <code>len(results)</code>. You should see at most{' '}
          <code>k</code> Documents. If the collection has fewer than <code>k</code> items, you get
          the whole collection.
        </p>
      </Section>

      <Section id="mmr" title="Maximum Marginal Relevance (MMR)">
        <p>
          Plain similarity search can return <strong>redundant</strong> chunks—three passages all about
          Arctic ice melt when the user wanted diverse climate angles. MMR picks the best match first, then
          adds documents that stay relevant but <em>dissimilar</em> to what is already selected.
        </p>
        <p>
          Tune <code>lambda_mult</code> between 0 and 1: <code>1.0</code> ≈ pure relevance;{' '}
          <code>0.0</code> maximizes diversity; <code>0.5</code> balances both.
        </p>
        <CodeBlock
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-community langchain-openai

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "lambda_mult": 0.5},
)
results = retriever.invoke("What is LangChain?")`}
          classification="Continuation"
        />
        <DiagramFrame caption="MMR: first take the closest chunk, then prefer relevant chunks that add new information">
          <FlowDiagram
            nodes={[
              { label: 'Fetch candidates', tone: 'ink' },
              { label: 'Pick best match', tone: 'accent' },
              { label: 'Penalize duplicates', tone: 'default' },
              { label: 'Diverse top-k', tone: 'warm' },
            ]}
          />
        </DiagramFrame>
        <h3>How MMR decides, in plain language</h3>
        <ol>
          <li>
            Retrieve a candidate pool larger than <code>k</code> (often controlled by{' '}
            <code>fetch_k</code>).
          </li>
          <li>Select the chunk most similar to the query.</li>
          <li>
            For each remaining slot, score candidates by a mix of query relevance and novelty versus
            chunks already chosen.
          </li>
          <li>
            Stop at <code>k</code> Documents.
          </li>
        </ol>
        <h3>Parameter rationale: lambda_mult</h3>
        <table className="compare-table">
          <thead>
            <tr>
              <th>
                <code>lambda_mult</code>
              </th>
              <th>Behavior</th>
              <th>Use when</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <code>1.0</code>
              </td>
              <td>Almost pure relevance, like ordinary similarity search</td>
              <td>You want the closest matches and duplicates are acceptable</td>
            </tr>
            <tr>
              <td>
                <code>0.5</code>
              </td>
              <td>Balance relevance and diversity</td>
              <td>Default teaching value; good first experiment</td>
            </tr>
            <tr>
              <td>
                <code>0.0</code>
              </td>
              <td>Maximize diversity among selected chunks</td>
              <td>The corpus is highly repetitive and you need coverage of angles</td>
            </tr>
          </tbody>
        </table>
        <p>
          Keep <code>k</code> small while you compare MMR with similarity. Print both result lists
          for the same query. If similarity returns three paraphrases of one paragraph and MMR
          returns three different subtopics, you have seen why MMR exists.
        </p>
      </Section>

      <Section id="multi-query" title="MultiQueryRetriever">
        <p>
          Vague questions (&quot;How can I stay healthy?&quot;) embed poorly and may surface irrelevant
          keyword matches (solar &quot;energy&quot; docs). Multi-Query asks an LLM to rewrite the question
          into several sharper variants, retrieves for each, then merges and deduplicates.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'User query', tone: 'ink' },
            { label: 'LLM rewrites', tone: 'default' },
            { label: 'Parallel retrieval', tone: 'accent' },
            { label: 'Merged docs', tone: 'warm' },
          ]}
          caption="One surface query → many embedding-friendly sub-queries"
        />
        <CodeBlock
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain langchain-openai

from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

base = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base,
    llm=ChatOpenAI(model="gpt-4o-mini"),
)

results = multi_query_retriever.invoke(
    "How to improve energy levels and maintain balance?"
)`}
          classification="Continuation"
        />
        <h3>Dry-run sketch of the rewrites</h3>
        <p>
          The original question is fuzzy. The LLM might propose variants such as:
        </p>
        <ul>
          <li>&quot;How can I increase daily energy without caffeine crashes?&quot;</li>
          <li>&quot;What habits improve work-life balance and sleep?&quot;</li>
          <li>&quot;Which foods and exercise routines support stamina?&quot;</li>
        </ul>
        <p>
          Each variant is retrieved separately with the base retriever. The union is deduplicated.
          A document that appears for two variants is kept once. The merged list is usually richer
          than a single embedding of the vague original sentence.
        </p>
        <Callout type="tip" title="Cost">
          Multi-query spends an extra LLM call to write variants, then several retrieval calls.
          Use it when questions are ambiguous. Skip it when queries are already precise.
        </Callout>
        <Callout type="note" title="Import path can move">
          Older notebooks import <code>MultiQueryRetriever</code> from{' '}
          <code>langchain.retrievers.multi_query</code>. Newer LangChain versions may place it in{' '}
          <code>langchain_classic</code>. If the import fails, check the installed package docs and
          keep the same <code>from_llm</code> pattern.
        </Callout>
      </Section>

      <Section id="compression" title="ContextualCompressionRetriever">
        <p>
          Retrieved chunks are often too long—one chunk might mention the Grand Canyon and photosynthesis.
          Feeding the whole chunk wastes context tokens and confuses the LLM.{' '}
          <strong>Contextual compression</strong> retrieves candidates, then runs a compressor (often an LLM)
          that keeps only query-relevant sentences.
        </p>
        <CodeBlock
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain langchain-openai

from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini"))

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)

compressed = compression_retriever.invoke("What is photosynthesis?")`}
          classification="Continuation"
        />
        <FlowDiagram
          nodes={[
            { label: 'Retrieve k=5', tone: 'ink' },
            { label: 'LLM extractor', tone: 'accent' },
            { label: 'Keep relevant lines', tone: 'default' },
            { label: 'Shorter Documents', tone: 'warm' },
          ]}
          caption="Compression happens after retrieval. The base retriever still chooses candidates."
        />
        <p>
          Suppose one retrieved chunk says: &quot;The Grand Canyon is a steep-sided canyon. Photosynthesis
          converts light into chemical energy. Parks attract millions of visitors.&quot; For the query
          &quot;What is photosynthesis?&quot;, the compressor should keep the photosynthesis sentence
          and drop the canyon tourism lines.
        </p>
        <Callout type="warn">
          Compression adds LLM latency and cost—use it when chunks are noisy or oversized, not on every
          query by default.
        </Callout>
        <p>
          After compression, Documents may be shorter than the indexed chunks. Metadata is usually
          preserved, so you can still cite the source. If compression returns empty{' '}
          <code>page_content</code>, the extractor decided nothing in that chunk answered the query.
        </p>
      </Section>

      <Section id="dry-run" title="Dry run: one question, four retriever behaviors">
        <p>
          Use a tiny climate corpus so you can see the lists change. Imagine these four chunks are
          already indexed:
        </p>
        <CodeBlock
          title="Toy corpus"
          language="text"
          code={`A. Arctic ice is melting faster than models predicted.
B. Satellite records show rapid Arctic ice loss this decade.
C. Coastal cities are planning sea walls against storm surge.
D. Farmers are testing drought-resistant wheat varieties.`}
        />
        <p>
          Query: <code>&quot;How is climate change affecting ice and coasts?&quot;</code>
        </p>
        <ol>
          <li>
            <strong>Similarity, k=3.</strong> A and B are both about ice, so both may appear, plus C
            about coasts. The ice story is duplicated.
          </li>
          <li>
            <strong>MMR, k=3, lambda_mult=0.5.</strong> A may be chosen first. B is relevant but
            similar to A, so C and D become more attractive. You are more likely to see ice, coasts,
            and maybe agriculture.
          </li>
          <li>
            <strong>Multi-query.</strong> The LLM might rewrite the question into an ice query and a
            coasts query. The merged set covers both angles even if one embedding of the original
            sentence leaned too hard toward ice.
          </li>
          <li>
            <strong>Compression.</strong> If chunk C also contains a long paragraph about tourism
            budgets, the compressor can keep the sea-wall sentence for this query.
          </li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: 'Same query', tone: 'ink' },
            { label: 'Similarity', tone: 'default' },
            { label: 'MMR / multi-query', tone: 'accent' },
            { label: 'Compressed docs', tone: 'warm' },
          ]}
          caption="Each strategy consumes the same question and returns a different Document list"
        />
        <p>Always print the intermediate list, not only the final LLM answer:</p>
        <CodeBlock
          title="Compare retrievers on one query"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

query = "How is climate change affecting ice and coasts?"

for name, r in [("similarity", sim_retriever), ("mmr", mmr_retriever)]:
    print("====", name, "====")
    for doc in r.invoke(query):
        print("-", doc.page_content[:120])`}
          classification="Continuation"
        />
      </Section>

      <Section id="more" title="Why so many retrievers?">
        <p>
          LangChain ships specialized retrievers for parent/child chunking (
          <code>ParentDocumentRetriever</code>), time decay, metadata-aware{' '}
          <code>SelfQueryRetriever</code>, and more. Pick the <strong>data source</strong> first, then layer
          the <strong>search strategy</strong> that fixes your failure mode—redundancy (MMR), ambiguity
          (multi-query), or bloated chunks (compression).
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Start simple',
              body: 'as_retriever() with similarity and a sensible k is your baseline.',
            },
            {
              title: 'Measure failures',
              body: 'Duplicate hits → MMR. Off-topic hits → multi-query. Huge noisy chunks → compression.',
            },
            {
              title: 'Stay Runnable-native',
              body: 'Compose retrieval with LCEL; avoid one-off get_relevant_documents glue in new code.',
            },
          ]}
        />
        <Callout type="tip" title="Go further">
          Parent-document retrieval, hybrid search, RRF, MMR tuning and reranking are taught with both
          custom Python and industry retrievers in{' '}
          <a href={`${import.meta.env.BASE_URL}advanced-rag/retrieval`}>Advanced RAG Module C</a>.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;A retriever is just another loader.&quot;</strong> Loaders read sources you
            name. Retrievers select Documents that match a query.
          </li>
          <li>
            <strong>&quot;similarity_search makes as_retriever unnecessary.&quot;</strong> Direct
            search works. The retriever wrapper is what LCEL, MMR, and later strategies expect.
          </li>
          <li>
            <strong>&quot;Larger k always improves answers.&quot;</strong> Extra chunks can add noise
            and cost. Raise <code>k</code> only when the needed evidence is missing.
          </li>
          <li>
            <strong>&quot;lambda_mult=0 is always smarter.&quot;</strong> Maximum diversity can admit
            weakly related chunks. Balance it against relevance.
          </li>
          <li>
            <strong>&quot;Compression replaces good chunking.&quot;</strong> Compression can trim a
            noisy hit. It cannot recover a fact that retrieval never fetched.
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
              <td>Retriever returns unrelated Documents</td>
              <td>Weak chunks, wrong embeddings, or <code>k</code> too high</td>
              <td>Print hits. Check that indexing used the same embedding model. Lower <code>k</code>.</td>
            </tr>
            <tr>
              <td>Three near-duplicate hits</td>
              <td>Similarity search on repetitive chunks</td>
              <td>
                Switch to <code>search_type=&quot;mmr&quot;</code> and try{' '}
                <code>lambda_mult=0.5</code>.
              </td>
            </tr>
            <tr>
              <td>Vague question retrieves off-topic pages</td>
              <td>The query embedding is underspecified</td>
              <td>Try <code>MultiQueryRetriever</code>, or rewrite the question yourself first.</td>
            </tr>
            <tr>
              <td>Hits are long and mixed-topic</td>
              <td>Chunks are too large</td>
              <td>Improve splitting, or add contextual compression for noisy queries.</td>
            </tr>
            <tr>
              <td>
                <code>WikipediaRetriever</code> network errors
              </td>
              <td>No internet, blocked API, or missing <code>wikipedia</code> package</td>
              <td>
                Install the extra, retry, and confirm <code>lang</code>.
              </td>
            </tr>
            <tr>
              <td>Import errors for multi-query or compression</td>
              <td>LangChain package layout changed</td>
              <td>
                Check whether the class lives in <code>langchain</code> or{' '}
                <code>langchain_classic</code> for your version.
              </td>
            </tr>
            <tr>
              <td>MMR results look random</td>
              <td>
                <code>lambda_mult</code> near 0, or <code>fetch_k</code> too small
              </td>
              <td>
                Move <code>lambda_mult</code> toward 0.5–1.0 and give MMR a larger candidate pool.
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Loader versus retriever">
          In one sentence each, say what a loader returns and what a retriever returns. Why does the
          retriever need a query?
        </Callout>
        <Callout type="info" title="Solution 1">
          A loader returns Documents extracted from a source such as a PDF or URL. A retriever
          returns the subset of Documents that are relevant to a question. Without a query, there is
          nothing to rank against.
        </Callout>

        <Callout type="exercise" title="Exercise 2 — Choose k">
          Your collection has 200 chunks. You set <code>{'search_kwargs={"k": 4}'}</code>. How
          many Documents should <code>invoke</code> return, and what is the risk of setting{' '}
          <code>k=50</code>?
        </Callout>
        <Callout type="info" title="Solution 2">
          You should receive 4 Documents. <code>k=50</code> stuffs the prompt with many weakly
          related chunks, raising cost and the chance of a muddled answer.
        </Callout>

        <Callout type="exercise" title="Exercise 3 — When to use MMR">
          Similarity search for a climate question returns three paraphrases of the same Arctic-ice
          paragraph. Which retriever setting do you try next, and what does{' '}
          <code>lambda_mult=0.5</code> mean?
        </Callout>
        <Callout type="info" title="Solution 3">
          Switch to MMR. <code>lambda_mult=0.5</code> balances relevance to the query with diversity
          among the selected chunks, so the second and third hits are less likely to repeat the first.
        </Callout>

        <Callout type="exercise" title="Exercise 4 — Match the failure to the tool">
          Match each failure to a retriever strategy: (a) vague health question, (b) duplicate ice
          passages, (c) a chunk that mixes photosynthesis with canyon tourism.
        </Callout>
        <Callout type="info" title="Solution 4">
          (a) <code>MultiQueryRetriever</code>. (b) MMR. (c){' '}
          <code>ContextualCompressionRetriever</code>. Start from plain{' '}
          <code>as_retriever()</code> similarity search, then add the strategy that fixes the failure
          you actually observed.
        </Callout>
      </Section>

      <DocPager path="/retrievers" />
    </article>
  )
}
