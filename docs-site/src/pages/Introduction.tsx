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
          { id: 'story', label: 'The engineering problem' },
          { id: 'what-is', label: 'What is LangChain?' },
          { id: 'chat-pdf', label: 'Chat-with-PDF case study' },
          { id: 'semantic-search', label: 'Semantic search' },
          { id: 'pipeline', label: 'End-to-end pipeline' },
          { id: 'challenges', label: 'Three big challenges' },
          { id: 'benefits', label: 'Key benefits' },
          { id: 'use-cases', label: 'What you can build' },
          { id: 'alternatives', label: 'Alternatives' },
          { id: 'misconceptions', label: 'Misconceptions' },
          { id: 'troubleshooting', label: 'Troubleshooting' },
          { id: 'exercises', label: 'Exercises' },
        ]}
      />

      <Section id="story" title="Start with a real product, not a definition">
        <p>
          You join a small ed-tech team. Students already upload a 1,000-page machine-learning
          textbook as a PDF. Product wants a chat box: &quot;What are the assumptions of linear
          regression?&quot; should return a grounded answer from <em>that book</em>, in a few seconds,
          without inventing page numbers or citations.
        </p>
        <p>
          Your first instinct as a backend engineer is reasonable: send the whole PDF to a chat model
          with the question. That is the naive approach. Walk through why it fails before we name any
          framework.
        </p>

        <h3>Why the naive approach fails</h3>
        <ul>
          <li>
            <strong>Context windows are finite.</strong> A 1,000-page book is hundreds of thousands of
            tokens. Many models cannot accept that much text in one request. Even models that can
            still charge you for every token you send.
          </li>
          <li>
            <strong>Cost and latency explode.</strong> Every question re-uploads the entire book.
            Ten students asking ten questions is a hundred full-book transfers.
          </li>
          <li>
            <strong>Quality drops.</strong> The model must sift thousands of irrelevant pages. The
            right paragraph about Gauss-Markov assumptions can drown in noise, so answers become
            vague or confidently wrong.
          </li>
          <li>
            <strong>Keyword search is not enough.</strong> Searching the PDF for the word
            &quot;assumptions&quot; returns every page that happens to use that English word—ethics
            assumptions, dataset assumptions, exam instructions—not the linear-regression section.
          </li>
        </ul>
        <p>
          The engineering problem is therefore: <em>find the few pages that actually answer this
          question, then ask the model to read only those pages.</em> That is retrieval plus
          generation. LangChain exists because wiring that pipeline by hand, across vendors, is
          tedious and fragile.
        </p>
        <Callout type="concept" title="Intuition before jargon">
          Think of a librarian. You do not hand the student the entire library. You find the two
          shelves that match the question, put those books on the table, and then the student reads.
          Semantic search is the librarian. The LLM is the student who writes the answer from what
          is on the table.
        </Callout>
      </Section>

      <Section id="what-is" title="What is LangChain?">
        <p>
          At its core, <strong>LangChain</strong> is an open-source framework designed for developing
          applications powered by <strong>large language models (LLMs)</strong>. Think of it as the
          orchestration layer between your product idea and a dozen specialized services: document
          loaders, embedding APIs, vector databases, and chat models from different vendors.
        </p>
        <p>
          An LLM is a model that takes text (and sometimes images) and produces text. ChatGPT is one
          product built on such a model. LangChain is not the model. It is the Python (and
          JavaScript) toolkit that helps you <em>call</em> models, <em>shape</em> the text you send
          them, and <em>connect</em> them to your files and databases.
        </p>
        <p>
          Without LangChain, you still <em>can</em> wire those pieces together—but every provider
          speaks a slightly different API dialect, and swapping OpenAI for Google Gemini or AWS S3 for
          Google Drive often means rewriting large chunks of glue code. LangChain standardizes those
          interfaces so you spend time on features, not boilerplate.
        </p>
        <Callout type="info" title="What LangChain is not">
          LangChain does not train GPT. It does not host your PDF. It does not magically make a weak
          model smart. It gives you reusable parts—loaders, splitters, embeddings, retrievers, prompt
          templates, chains—so a Chat-with-PDF app is composition, not a pile of one-off HTTP calls.
        </Callout>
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

        <DiagramFrame caption="High-level flow: retrieve only what matters, then generate">
          <FlowDiagram
            nodes={[
              { label: 'User uploads PDF', tone: 'ink' },
              { label: 'Store & index', tone: 'default' },
              { label: 'Semantic search', tone: 'accent' },
              { label: 'System query + context', tone: 'warm' },
              { label: 'LLM ("the Brain")', tone: 'accent' },
            ]}
          />
        </DiagramFrame>

        <h3>Read the diagram arrow by arrow</h3>
        <ol>
          <li>
            <strong>User uploads PDF → Store &amp; index.</strong> The file leaves the browser and
            lands in durable storage. Indexing means: extract text, cut it into chunks, turn each
            chunk into a vector, and save those vectors so later searches are fast. Indexing is
            usually done once per upload, not once per question.
          </li>
          <li>
            <strong>Store &amp; index → Semantic search.</strong> When a question arrives, the system
            does not scan the raw PDF with <code>if &quot;assumptions&quot; in page</code>. It
            searches the index by meaning and returns the closest chunks.
          </li>
          <li>
            <strong>Semantic search → System query + context.</strong> Retrieved chunks are pasted
            into a prompt together with the original question. The prompt typically says: answer
            using only this context.
          </li>
          <li>
            <strong>System query + context → LLM (&quot;the Brain&quot;).</strong> The model reads
            the constructed prompt and writes the answer. It never sees the other 990 pages.
          </li>
        </ol>

        <h3>High-level architecture</h3>
        <ol>
          <li>
            <strong>PDF storage</strong> — The uploaded file lives in durable storage (for example AWS
            S3 or a database). Storage keeps the original bytes. The search index is a separate
            derived artifact.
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
            NLU here means: understand that &quot;assumptions of linear regression&quot; is a
            statistics question, not a request to list every assumption in the book.
          </li>
        </ol>

        <Callout type="warn" title="Why keyword search fails">
          Searching for exact words like &quot;assumptions&quot; returns too many irrelevant hits.
          What you want is <strong>semantic search</strong>: match by meaning so pages 372 and 461
          surface even if they never use that exact phrase in the way the user typed it.
        </Callout>

        <h3>Dry run: one student question</h3>
        <p>
          Student asks: &quot;What are the assumptions of linear regression?&quot;
        </p>
        <ol>
          <li>The PDF was already indexed last night. The original file still sits in S3.</li>
          <li>
            Semantic search returns, conceptually, two chunks: page 372 (Gauss-Markov assumptions)
            and page 461 (when those assumptions fail).
          </li>
          <li>
            The system builds a prompt whose context is those two chunks and whose question is the
            student&apos;s sentence.
          </li>
          <li>
            The LLM answers from that context: linearity, independence, homoscedasticity, and so on.
            If the retrieved pages do not mention a fact, a well-written prompt tells the model not
            to invent it.
          </li>
        </ol>
      </Section>

      <Section id="semantic-search" title="How semantic search works">
        <p>
          Consider three short paragraphs about cricketers and the query: &quot;How many runs has Virat
          scored?&quot; Keyword search might miss nuance; semantic search embeds text and queries into
          the same vector space and picks the closest match.
        </p>
        <p>
          <strong>Intuition:</strong> computers cannot compare meaning directly. They can compare
          lists of numbers. An embedding model reads a sentence and emits a list of floats—often
          hundreds or thousands of numbers—so that sentences with similar meaning land near each other
          in that numeric space. &quot;Virat Kohli is known for aggressive batting&quot; should sit
          closer to &quot;How many runs has Virat scored?&quot; than a sentence about Jasprit
          Bumrah&apos;s bowling action.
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
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import OpenAIEmbeddings

# OpenAIEmbeddings is LangChain's wrapper around OpenAI's embedding API.
# model= chooses which embedding network to call. text-embedding-3-small
# is cheaper and smaller than text-embedding-3-large.
embedding = OpenAIEmbeddings(model="text-embedding-3-small")

paragraphs = [
    "Virat Kohli is known for aggressive batting and chasing totals.",
    "Jasprit Bumrah is a fast bowler with a unique action.",
    "Rohit Sharma holds records for double centuries in ODIs.",
]
query = "How many runs has Virat scored?"

# embed_documents: list of strings in → list of vectors out.
# Conceptually:
#   doc_vectors[0] ≈ [0.021, -0.118, 0.044, ...]   # Virat paragraph
#   doc_vectors[1] ≈ [-0.090, 0.033, 0.201, ...]   # Bumrah paragraph
#   doc_vectors[2] ≈ [0.015, -0.070, 0.012, ...]   # Rohit paragraph
# Length of each inner list depends on the model (often 1536 for this family
# unless you request fewer dimensions).
doc_vectors = embedding.embed_documents(paragraphs)

# embed_query: one string in → one vector out, same dimensionality.
# query_vector ≈ [0.019, -0.101, 0.051, ...]
query_vector = embedding.embed_query(query)

# In production you compare query_vector to doc_vectors
# (cosine similarity) and take the top-k matches.`}
          classification="Standalone — API Required"
        />

        <h3>What those operations actually do</h3>
        <ul>
          <li>
            <code>OpenAIEmbeddings(...)</code> constructs a client object. No network call happens
            yet. The API key is read from the environment (typically <code>OPENAI_API_KEY</code> via
            a <code>.env</code> file)—never hard-code a real key in source.
          </li>
          <li>
            <code>embed_documents(paragraphs)</code> sends the three strings to the embedding API and
            returns a Python list of three lists of floats. Order is preserved: index 0 is the Virat
            paragraph.
          </li>
          <li>
            <code>embed_query(query)</code> embeds a single string. LangChain keeps this method
            separate because some providers historically used slightly different instructions for
            queries versus documents. Always embed queries and documents with the <em>same</em> model.
          </li>
        </ul>

        <CodeBlock
          title="Conceptual intermediate values (numbers shortened)"
          code={`# After the two embed calls, your program holds something like:
#
# doc_vectors = [
#   [ 0.021, -0.118,  0.044, ... ],  # paragraph 0, Virat
#   [-0.090,  0.033,  0.201, ... ],  # paragraph 1, Bumrah
#   [ 0.015, -0.070,  0.012, ... ],  # paragraph 2, Rohit
# ]
# query_vector = [0.019, -0.101, 0.051, ...]
#
# Cosine similarity scores (illustrative, not live API output):
#   Virat paragraph : 0.86
#   Bumrah paragraph: 0.31
#   Rohit paragraph : 0.54
#
# Nearest neighbor = paragraph 0. That chunk is what you would
# paste into the LLM prompt for this question.`}
          language="text"
          classification="Illustrative Excerpt"
        />

        <h3>Dry run: three paragraphs, one query</h3>
        <ol>
          <li>Embed the three paragraphs → three vectors of equal length.</li>
          <li>Embed the query with the same model → one vector of that same length.</li>
          <li>
            Compute cosine similarity between the query vector and each document vector. Cosine
            similarity is 1.0 when two vectors point the same direction, near 0 when they are
            unrelated, and negative when they point opposite ways. For text embeddings you mostly
            care about ranking, not the absolute number.
          </li>
          <li>
            Sort by score. The Virat paragraph wins even though the query asked about &quot;runs&quot;
            and the paragraph never used that word. Meaning matched; keywords did not have to.
          </li>
        </ol>
        <Callout type="warn" title="Common mistake">
          Mixing embedding models is a silent bug. If documents were embedded with
          <code>text-embedding-3-small</code> and the query is embedded with a MiniLM model, the
          vectors live in unrelated spaces. Similarity scores become noise. Pin one embedding model
          for the life of an index.
        </Callout>
      </Section>

      <Section id="pipeline" title="Complete low-level pipeline">
        <p>
          The high-level Chat-with-PDF story becomes a concrete pipeline. Half of it runs when the
          PDF is uploaded (indexing). Half of it runs when the student asks a question (retrieval +
          generation).
        </p>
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

        <h3>Read the pipeline diagram arrow by arrow</h3>
        <ol>
          <li>
            <strong>S3 / storage → Document loader.</strong> Bytes on disk are useless to a text
            model. The loader opens the PDF and yields LangChain <code>Document</code> objects:
            each has <code>page_content</code> (the extracted text) and <code>metadata</code> (page
            number, source path).
          </li>
          <li>
            <strong>Document loader → Text splitter.</strong> A full page or chapter may still be
            too large, or too coarse, for precise retrieval. The splitter cuts text into overlapping
            chunks so a sentence that sits on a boundary is not lost.
          </li>
          <li>
            <strong>Text splitter → Embedding model.</strong> Each chunk becomes one vector. After
            this step you have two parallel lists: the original chunk texts, and their vectors.
          </li>
          <li>
            <strong>Embedding model → Vector store.</strong> Vectors plus metadata are written to
            FAISS, Chroma, Pinecone, or a similar store. Later searches do not re-embed the whole
            book.
          </li>
          <li>
            <strong>Vector store → Retriever → LLM.</strong> At query time the retriever embeds the
            question, asks the store for the top-<em>k</em> chunks, and those chunks become the
            context for the LLM call.
          </li>
        </ol>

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
            vectors). After splitting, the count is &quot;number of chunks,&quot; which may be more
            than 1,000 if a page becomes several chunks.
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
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-community langchain-text-splitters langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# PyPDFLoader knows how to open a PDF path and extract text per page.
loader = PyPDFLoader("ml_textbook.pdf")

# load() returns a list of Document objects, typically one per page:
#   pages[0].page_content  → text of page 1
#   pages[0].metadata      → {"source": "ml_textbook.pdf", "page": 0}
pages = loader.load()

# chunk_size=1000     → try to keep each chunk around 1000 characters
# chunk_overlap=150   → neighboring chunks share 150 characters so a
#                       sentence split across a boundary still appears intact
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

# split_documents keeps metadata and returns a longer list of smaller Documents.
chunks = splitter.split_documents(pages)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# from_documents embeds every chunk and builds an in-memory FAISS index.
vectorstore = FAISS.from_documents(chunks, embeddings)

# save_local writes the index to disk so the next process does not re-embed.
vectorstore.save_local("faiss_ml_book")

# Later, at query time:
# as_retriever wraps the store with a search interface.
# search_kwargs={"k": 4} means "return the 4 nearest chunks."
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# invoke(question) embeds the question, searches, and returns Document objects.
docs = retriever.invoke("What are the assumptions of linear regression?")
# Conceptual result:
#   docs[0].page_content → "...linear regression assumes a linear relationship..."
#   docs[1].page_content → "...homoscedasticity means constant variance..."
#   len(docs) == 4`}
          classification="Standalone — API Required"
        />

        <h3>Dry run: from PDF path to four chunks</h3>
        <ol>
          <li>
            <code>loader.load()</code> might return 1,000 <code>Document</code> objects, one per
            page.
          </li>
          <li>
            The splitter might emit ~2,400 chunks, because long pages become two or three pieces
            with overlap.
          </li>
          <li>
            <code>FAISS.from_documents</code> calls the embedding model ~2,400 times (batched under
            the hood) and stores 2,400 vectors.
          </li>
          <li>
            <code>retriever.invoke(...)</code> embeds one question and returns 4{' '}
            <code>Document</code> objects—the raw material for the prompt, not yet the final answer.
          </li>
        </ol>
        <Callout type="practice" title="Industry practice">
          Indexing is a batch job. Query time should only embed the new question and search. If your
          script re-embeds the whole book on every user message, you rebuilt the library instead of
          asking the librarian.
        </Callout>
      </Section>

      <Section id="challenges" title="Three challenges LangChain helps solve">
        <p>
          Before frameworks like this, shipping the Chat-with-PDF product meant solving three
          separate engineering problems. LangChain mainly attacks the third, but you should see all
          three so you know which layer you are standing on.
        </p>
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

        <p>
          The preview below is an LCEL chain: LangChain Expression Language, the pipe syntax{' '}
          <code>|</code> that feeds one step into the next. You will study chains properly later.
          For now, read it as a recipe that assumes <code>retriever</code> already exists from the
          previous sketch.
        </p>

        <CodeBlock
          title="Orchestration in one LCEL chain (preview)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-openai langchain-core

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ChatOpenAI is the chat-model wrapper. model= selects the hosted brain.
llm = ChatOpenAI(model="gpt-4o-mini")

# ChatPromptTemplate.from_messages builds a role-based prompt.
# {context} and {question} are placeholders filled at invoke time.
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the context below.\\n\\n{context}"),
    ("human", "{question}"),
])

def format_docs(docs):
    # Retriever returns Document objects. The prompt needs one string.
    # page_content is the chunk text; we join chunks with blank lines.
    return "\\n\\n".join(d.page_content for d in docs)

# Read left to right:
# 1. Build a dict: context = retriever then format_docs; question = the raw input
# 2. Fill the prompt
# 3. Call the LLM
# 4. Pull plain text out of the chat message object
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = chain.invoke("What are the assumptions of linear regression?")
# answer is a Python str, e.g. "Linear regression assumes..."
# Without StrOutputParser(), llm.invoke would return a message object
# and you would read answer.content instead.`}
          classification="Continuation"
        />

        <h3>Dry run of the LCEL chain</h3>
        <ol>
          <li>
            Input to <code>chain.invoke</code> is the string{' '}
            <code>&quot;What are the assumptions of linear regression?&quot;</code>.
          </li>
          <li>
            <code>RunnablePassthrough()</code> copies that string into the <code>question</code>{' '}
            field unchanged.
          </li>
          <li>
            <code>retriever | format_docs</code> fetches four documents and joins their{' '}
            <code>page_content</code> into one context string.
          </li>
          <li>
            <code>prompt</code> produces messages: a system message containing the context, and a
            human message containing the question.
          </li>
          <li>
            <code>llm</code> returns an AI message. <code>StrOutputParser()</code> extracts{' '}
            <code>.content</code> so the chain&apos;s return value is a plain string.
          </li>
        </ol>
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
        <p>
          Memory deserves a plain-language note: LLM HTTP APIs are stateless. The model does not
          remember your previous message unless your application sends that history again. LangChain
          memory helpers (and, in modern code, explicit message lists) exist so follow-up questions
          still resolve pronouns like &quot;that.&quot;
        </p>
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
        <p>
          Notice the pattern: almost every use case is &quot;LLM plus something the LLM does not
          natively have&quot;—your documents, your tools, your conversation history, or a multi-step
          workflow. That &quot;plus&quot; is the orchestration LangChain is for.
        </p>
      </Section>

      <Section id="alternatives" title="Alternatives to LangChain">
        <p>
          LangChain is not the only framework for LLM applications. Two popular alternatives mentioned
          in the series are <strong>LlamaIndex</strong> and <strong>Haystack</strong>. The right choice
          depends on pricing, team preference, and whether your workload is retrieval-heavy, agent-heavy,
          or mostly prompt orchestration.
        </p>
        <ul>
          <li>
            <strong>LlamaIndex</strong> is often chosen when the center of the product is indexing
            and querying documents.
          </li>
          <li>
            <strong>Haystack</strong> is a pipeline framework popular for search and RAG systems,
            especially in teams that already think in NLP pipelines.
          </li>
          <li>
            You can also call provider SDKs directly. That is fine for a one-model demo. It becomes
            expensive when you add retrieval, swapping vendors, or multi-step chains.
          </li>
        </ul>
        <Callout type="tip" title="How this docs site is organized">
          The next page maps LangChain’s <strong>six core components</strong>—Models, Prompts, Chains,
          Indexes, Memory, and Agents—so you have a roadmap before diving into code in Videos 3–6.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Misconceptions beginners hit on day one">
        <ul>
          <li>
            <strong>&quot;LangChain is an LLM.&quot;</strong> It is a framework that calls LLMs. The
            intelligence lives in the model provider or in weights you host yourself.
          </li>
          <li>
            <strong>&quot;If I paste the PDF into ChatGPT, I have built Chat-with-PDF.&quot;</strong>{' '}
            You have built a demo that fails on long books, private files, cost, and repeatability.
          </li>
          <li>
            <strong>&quot;Semantic search understands the question the way a human does.&quot;</strong>{' '}
            It ranks vectors by similarity. It can still retrieve a nearby-but-wrong chunk. Prompt
            instructions and evaluation still matter.
          </li>
          <li>
            <strong>&quot;The retriever returns the answer.&quot;</strong> The retriever returns
            source chunks. The LLM writes the answer from those chunks.
          </li>
          <li>
            <strong>&quot;More context is always better.&quot;</strong> Stuffing twenty loosely
            related chunks into the prompt recreates the naive &quot;send the whole book&quot;
            problem at smaller scale.
          </li>
        </ul>
      </Section>

      <Section id="troubleshooting" title="Troubleshooting the first pipeline">
        <ul>
          <li>
            <strong>ImportError for langchain_openai or PyPDFLoader.</strong> Install the provider
            and community packages in the same virtual environment you use to run the script.
            LangChain split into many packages; <code>pip install langchain</code> alone is not
            enough.
          </li>
          <li>
            <strong>Authentication error.</strong> Load keys from environment variables. Confirm
            <code>load_dotenv()</code> ran and that <code>.env</code> sits where the process starts.
            Never paste a live key into a notebook you might share.
          </li>
          <li>
            <strong>PDF loads as empty pages.</strong> Some PDFs are scanned images. A text loader
            extracts nothing useful. You need OCR before embeddings can work.
          </li>
          <li>
            <strong>Retriever returns irrelevant chunks.</strong> Check that query and documents used
            the same embedding model, that chunks are not enormous, and that <code>k</code> is not
            so large that noise floods the prompt.
          </li>
          <li>
            <strong>FAISS save/load fails on Windows paths.</strong> Use a simple local folder name
            without special characters while you learn, and confirm the process has write permission.
          </li>
        </ul>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Diagnose the naive design">
          A teammate proposes: &quot;On every question, base64-encode the PDF and send it with the
          user message.&quot; List three concrete failure modes for a 1,000-page textbook, and name
          the pipeline stage that replaces each failure.
        </Callout>
        <p>
          <strong>Solution explanation.</strong> Failure 1: the payload may exceed the model context
          window → text splitter + retriever send only top-<em>k</em> chunks. Failure 2: every
          question re-pays for the whole book → embed once, store vectors, embed only the query
          later. Failure 3: irrelevant pages dilute the answer → semantic search selects pages by
          meaning before the LLM writes anything.
        </p>

        <Callout type="exercise" title="Exercise 2 — Trace one retrieval">
          Using the cricket paragraphs in the semantic-search section, the query is &quot;Who is
          famous as a fast bowler?&quot; Which paragraph should win, and why would keyword search on
          the word &quot;famous&quot; be a weaker strategy?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> The Bumrah paragraph should rank first because its
          meaning is about a fast bowler. The word &quot;famous&quot; may not appear in any
          paragraph, so keyword search can return nothing even though a human sees the match
          immediately. Semantic search compares embeddings, so &quot;fast bowler&quot; can match
          without sharing the query&apos;s exact adjectives.
        </p>

        <Callout type="exercise" title="Exercise 3 — Read the LCEL preview">
          In the orchestration chain, what Python type goes into <code>format_docs</code>, what type
          comes out, and why can the prompt not consume the retriever output directly?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> <code>format_docs</code> receives a list of{' '}
          <code>Document</code> objects and returns one string. The prompt placeholders{' '}
          <code>{'{context}'}</code> and <code>{'{question}'}</code> expect text (or values that
          stringify cleanly), not a list of Document objects. Joining <code>page_content</code> is
          the adapter between retrieval and prompting.
        </p>
      </Section>

      <DocPager path="/introduction" />
    </>
  )
}
