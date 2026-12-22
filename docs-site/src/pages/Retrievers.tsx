import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'definition', label: 'What is a retriever?' },
  { id: 'taxonomy', label: 'Two axes' },
  { id: 'wikipedia', label: 'WikipediaRetriever' },
  { id: 'vector', label: 'VectorStoreRetriever' },
  { id: 'mmr', label: 'MMR' },
  { id: 'multi-query', label: 'MultiQueryRetriever' },
  { id: 'compression', label: 'Contextual compression' },
  { id: 'more', label: 'Other retrievers' },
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
      </Section>

      <Section id="wikipedia" title="WikipediaRetriever">
        <p>
          Hits the Wikipedia API with keyword search and returns the top articles as Documents—great for
          demos without managing your own index.
        </p>
        <CodeBlock
          code={`from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2, lang="en")
docs = retriever.invoke(
    "the geopolitical history of india and pakistan from the 20th century"
)
for i, doc in enumerate(docs):
    print(f"--- Result {i + 1} ---")
    print(doc.page_content[:500])`}
        />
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
          code={`from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(),
    collection_name="my_collection",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
results = retriever.invoke("What is Chroma used for?")`}
        />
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
          code={`from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "lambda_mult": 0.5},
)
results = retriever.invoke("What is LangChain?")`}
        />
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
          code={`from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

base = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base,
    llm=ChatOpenAI(model="gpt-4o-mini"),
)

results = multi_query_retriever.invoke(
    "How to improve energy levels and maintain balance?"
)`}
        />
      </Section>

      <Section id="compression" title="ContextualCompressionRetriever">
        <p>
          Retrieved chunks are often too long—one chunk might mention the Grand Canyon and photosynthesis.
          Feeding the whole chunk wastes context tokens and confuses the LLM.{' '}
          <strong>Contextual compression</strong> retrieves candidates, then runs a compressor (often an LLM)
          that keeps only query-relevant sentences.
        </p>
        <CodeBlock
          code={`from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini"))

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)

compressed = compression_retriever.invoke("What is photosynthesis?")`}
        />
        <Callout type="warn">
          Compression adds LLM latency and cost—use it when chunks are noisy or oversized, not on every
          query by default.
        </Callout>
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

      <DocPager path="/retrievers" />
    </article>
  )
}