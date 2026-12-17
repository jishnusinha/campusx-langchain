import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

export default function Introduction() {
  return (
    <>
      <DocHero
        kicker="Video 1 · Foundations"
        title="Introduction to LangChain"
        subtitle="LangChain is an open-source framework for building applications powered by large language models. The best way to understand why it exists is not memorizing a definition—it is walking through a real system design problem and seeing where the friction lives."
        toc={[
          { id: 'what-is', label: 'What is LangChain?' },
          { id: 'chat-pdf', label: 'Chat-with-PDF case study' },
          { id: 'semantic-search', label: 'Semantic search' },
          { id: 'pipeline', label: 'End-to-end pipeline' },
          { id: 'challenges', label: 'Three big challenges' },
          { id: 'benefits', label: 'Key benefits' },
          { id: 'use-cases', label: 'What you can build' },
          { id: 'alternatives', label: 'Alternatives' },
        ]}
      />

      <Section id="what-is" title="What is LangChain?">
        <p>
          At its core, <strong>LangChain</strong> is an open-source framework designed for developing
          applications powered by <strong>large language models (LLMs)</strong>. Think of it as the
          orchestration layer between your product idea and a dozen specialized services: document
          loaders, embedding APIs, vector databases, and chat models from different vendors.
        </p>
        <p>
          Without LangChain, you still <em>can</em> wire those pieces together—but every provider
          speaks a slightly different API dialect, and swapping OpenAI for Google Gemini or AWS S3 for
          Google Drive often means rewriting large chunks of glue code. LangChain standardizes those
          interfaces so you spend time on features, not boilerplate.
        </p>
      </Section>

      <Section id="chat-pdf" title='The "Chat with PDF" case study'>
        <p>
          Imagine an app where users upload a PDF—say, a 1,000-page machine learning textbook—and ask
          questions in natural language:
        </p>
        <ul>
          <li>&quot;Explain page 5 as if I am five years old.&quot;</li>
          <li>&quot;Generate a True/False exercise on linear regression.&quot;</li>
          <li>&quot;What are the assumptions of linear regression?&quot;</li>
        </ul>
        <p>
          A naive approach might dump the entire book into the model on every question. That is like
          handing a teacher the full textbook when you only need one page—it is slow, expensive, and
          often hurts answer quality because the model must sift through irrelevant context.
        </p>

        <FlowDiagram
          nodes={[
            { label: 'User uploads PDF', tone: 'ink' },
            { label: 'Store & index', tone: 'default' },
            { label: 'Semantic search', tone: 'accent' },
            { label: 'System query + context', tone: 'warm' },
            { label: 'LLM ("the Brain")', tone: 'accent' },
          ]}
          caption="High-level flow: retrieve only what matters, then generate"
        />

        <h3>High-level architecture</h3>
        <ol>
          <li>
            <strong>PDF storage</strong> — The uploaded file lives in durable storage (for example AWS
            S3 or a database).
          </li>
          <li>
            <strong>User query and search</strong> — When the user asks about linear regression
            assumptions, the system must find the right pages—not every page that happens to contain the
            word &quot;assumptions.&quot;
          </li>
          <li>
            <strong>System query construction</strong> — Retrieved chunks are combined with the
            original question into a single prompt the LLM can answer faithfully.
          </li>
          <li>
            <strong>The Brain (LLM)</strong> — Needs natural language understanding (NLU) and
            context-aware text generation: read <em>only</em> the supplied pages and answer from them.
          </li>
        </ol>

        <Callout type="warn" title="Why keyword search fails">
          Searching for exact words like &quot;assumptions&quot; returns too many irrelevant hits.
          What you want is <strong>semantic search</strong>: match by meaning so pages 372 and 461
          surface even if they never use that exact phrase in the way the user typed it.
        </Callout>
      </Section>

      <Section id="semantic-search" title="How semantic search works">
        <p>
          Consider three short paragraphs about cricketers and the query: &quot;How many runs has Virat
          scored?&quot; Keyword search might miss nuance; semantic search embeds text and queries into
          the same vector space and picks the closest match.
        </p>

        <FeatureGrid
          items={[
            {
              title: 'Embeddings',
              body: 'Each paragraph is converted into a vector (a list of numbers) using models like Word2Vec, Doc2Vec, or BERT—capturing semantic meaning in high-dimensional space.',
            },
            {
              title: 'Query embedding',
              body: 'The user question is embedded with the same model so query and documents live in comparable dimensions.',
            },
            {
              title: 'Similarity matching',
              body: 'Compare the query vector to all stored paragraph vectors; the nearest neighbor is the most relevant chunk to send to the LLM.',
            },
          ]}
        />

        <CodeBlock
          title="Mini illustration: embed query + documents (conceptual)"
          code={`from langchain_openai import OpenAIEmbeddings

embedding = OpenAIEmbeddings(model="text-embedding-3-small")

paragraphs = [
    "Virat Kohli is known for aggressive batting and chasing totals.",
    "Jasprit Bumrah is a fast bowler with a unique action.",
    "Rohit Sharma holds records for double centuries in ODIs.",
]
query = "How many runs has Virat scored?"

doc_vectors = embedding.embed_documents(paragraphs)
query_vector = embedding.embed_query(query)

# In production you compare query_vector to doc_vectors
# (cosine similarity) and take the top-k matches.`}
        />
      </Section>

      <Section id="pipeline" title="Complete low-level pipeline">
        <FlowDiagram
          nodes={[
            { label: 'S3 / storage', tone: 'ink' },
            { label: 'Document loader', tone: 'default' },
            { label: 'Text splitter', tone: 'warm' },
            { label: 'Embedding model', tone: 'accent' },
            { label: 'Vector store', tone: 'default' },
            { label: 'Retriever → LLM', tone: 'accent' },
          ]}
          caption="Indexing path (offline) and retrieval path (at query time)"
        />

        <ol>
          <li>Upload and store the PDF in cloud storage.</li>
          <li>
            <strong>Document loader</strong> — Loads the PDF into your application as LangChain{' '}
            <code>Document</code> objects.
          </li>
          <li>
            <strong>Text splitter (chunking)</strong> — Splits a 1,000-page book into pages,
            paragraphs, or chapters so each chunk fits model limits and retrieves cleanly.
          </li>
          <li>
            <strong>Embedding model</strong> — Produces one vector per chunk (1,000 pages → 1,000
            vectors).
          </li>
          <li>
            <strong>Vector store</strong> — Persists embeddings for fast similarity search later.
          </li>
          <li>
            <strong>At query time</strong> — Embed the user question, fetch top-<em>k</em> similar
            chunks, build the system query, and call the LLM for the final answer.
          </li>
        </ol>

        <CodeBlock
          title="Sketch: load, split, embed, store (LangChain-style)"
          code={`from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("ml_textbook.pdf")
pages = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(pages)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_ml_book")

# Later, at query time:
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
docs = retriever.invoke("What are the assumptions of linear regression?")`}
        />
      </Section>

      <Section id="challenges" title="Three challenges LangChain helps solve">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Challenge</th>
              <th>What was hard</th>
              <th>Modern solution</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1. Building the Brain</td>
              <td>NLU + context-aware generation from scratch</td>
              <td>LLMs (Transformers, BERT, GPT family)—you call an API instead of training your own</td>
            </tr>
            <tr>
              <td>2. Hosting cost</td>
              <td>100+ GB models on your own servers</td>
              <td>Hosted APIs (OpenAI, Anthropic, Google)—pay per token used</td>
            </tr>
            <tr>
              <td>3. Orchestration</td>
              <td>S3, loaders, splitters, embeddings, vector DB, LLM—swap one piece, rewrite integrations</td>
              <td>
                <strong>LangChain</strong>—plug-and-play components and chains (LCEL) with minimal code
                changes when you switch providers
              </td>
            </tr>
          </tbody>
        </table>

        <CodeBlock
          title="Orchestration in one LCEL chain (preview)"
          code={`from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the context below.\\n\\n{context}"),
    ("human", "{question}"),
])

def format_docs(docs):
    return "\\n\\n".join(d.page_content for d in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = chain.invoke("What are the assumptions of linear regression?")`}
        />
      </Section>

      <Section id="benefits" title="Key benefits of LangChain">
        <FeatureGrid
          items={[
            {
              title: 'Chains',
              body: 'Connect multiple steps into a pipeline where one component’s output becomes the next input—sequential, parallel, or conditional flows without manual glue.',
            },
            {
              title: 'Model-agnostic development',
              body: 'Swap OpenAI ↔ Gemini or change storage backends by changing a line or two while keeping .invoke() and parsing patterns familiar.',
            },
            {
              title: 'Rich ecosystem',
              body: 'Built-in integrations for PDF/Excel loaders, text splitters, embedding models, and vector databases (FAISS, Pinecone, Chroma, and more).',
            },
            {
              title: 'Memory',
              body: 'Remember conversation context across turns so follow-ups like “multiply that by 10” still make sense after the model said “2 is greater.”',
            },
          ]}
        />
      </Section>

      <Section id="use-cases" title="What can you build?">
        <ul>
          <li>
            <strong>Conversational chatbots</strong> — Tier-1 customer support for companies at scale
            (food delivery, ride-sharing), escalating to humans when needed.
          </li>
          <li>
            <strong>AI knowledge assistants</strong> — Chat over your private data (course lectures,
            internal wikis) without sending everything to a public chat UI.
          </li>
          <li>
            <strong>AI agents</strong> — Chatbots that call tools: book flights, run calculators, hit
            weather APIs—reasoning step by step before acting.
          </li>
          <li>
            <strong>Workflow automation</strong> — Personal, professional, or enterprise pipelines
            driven by LLM decisions.
          </li>
          <li>
            <strong>Summarization and research</strong> — Long papers and private documents without
            hitting public context limits or data-privacy concerns.
          </li>
        </ul>
      </Section>

      <Section id="alternatives" title="Alternatives to LangChain">
        <p>
          LangChain is not the only framework for LLM applications. Two popular alternatives mentioned
          in the series are <strong>LlamaIndex</strong> and <strong>Haystack</strong>. The right choice
          depends on pricing, team preference, and whether your workload is retrieval-heavy, agent-heavy,
          or mostly prompt orchestration.
        </p>
        <Callout type="tip" title="How this docs site is organized">
          The next page maps LangChain’s <strong>six core components</strong>—Models, Prompts, Chains,
          Indexes, Memory, and Agents—so you have a roadmap before diving into code in Videos 3–6.
        </Callout>
      </Section>

      <DocPager path="/introduction" />
    </>
  )
}