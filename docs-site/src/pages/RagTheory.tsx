import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'why-rag', label: 'Why RAG?' },
  { id: 'fine-tuning', label: 'Fine-tuning' },
  { id: 'icl-to-rag', label: 'From ICL to RAG' },
  { id: 'architecture', label: '4-step architecture' },
  { id: 'compare', label: 'RAG vs fine-tuning' },
]

export default function RagTheory() {
  return (
    <article className="doc">
      <DocHero
        kicker="Video 14 · RAG Applications"
        title="RAG Theory & Architecture"
        subtitle="Retrieval-Augmented Generation makes a frozen language model useful on your private, fresh, and factual data—without retraining billions of parameters every time a document changes."
        toc={toc}
      />

      <Section id="why-rag" title="Why do we need RAG?">
        <p>
          Large language models store what they learned during pre-training inside their weights—
          <strong> parametric knowledge</strong>. Users reach that knowledge through prompting, but
          three recurring gaps break the simple “ask the model” flow:
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Private data',
              body: 'A general model never saw your course videos, internal wikis, or customer tickets. Ask about learnwith.campusx.in from ChatGPT and it guesses.',
            },
            {
              title: 'Stale knowledge',
              body: 'Every LLM has a training cutoff. Without live retrieval or search, current-affairs questions are out of scope.',
            },
            {
              title: 'Hallucination',
              body: 'Models generate probabilistically. They can sound confident while inventing facts—Einstein playing football for Germany, for example.',
            },
          ]}
        />
        <Callout type="info" title="Playlist recap">
          Videos 10–13 already covered the four mechanical building blocks: document loaders, text
          splitters, vector stores, and retrievers. This page explains <em>why</em> those pieces exist
          and how they snap together into one architecture.
        </Callout>
      </Section>

      <Section id="fine-tuning" title="Approach 1: Fine-tuning (and its limits)">
        <p>
          Fine-tuning is like sending a broadly educated graduate through company onboarding: you take a
          pre-trained model and continue training on a smaller, domain-specific dataset so it internalizes
          your terminology and task style.
        </p>
        <p>Common methods include supervised fine-tuning (SFT) on labeled prompt → answer pairs, continued
          pre-training on raw domain text, RLHF, and parameter-efficient adapters such as LoRA and QLoRA.</p>
        <FlowDiagram
          nodes={[
            { label: 'Collect labeled data', tone: 'ink' },
            { label: 'Choose SFT / LoRA', tone: 'default' },
            { label: 'Train & evaluate', tone: 'accent' },
            { label: 'Deploy new weights', tone: 'warm' },
          ]}
          caption="Typical 4-step supervised fine-tuning workflow"
        />
        <Callout type="warn" title="When fine-tuning hurts">
          Retraining large models is expensive, needs ML expertise, and must be repeated whenever data
          changes—every new lecture or removed policy doc triggers another training cycle. RAG sidesteps
          that by updating an external index instead of the model weights.
        </Callout>
      </Section>

      <Section id="icl-to-rag" title="From in-context learning to RAG">
        <p>
          <strong>In-context learning (ICL)</strong>—few-shot prompting without weight updates—emerged
          strongly once models scaled (e.g. GPT-3). Instead of baking task examples into the prompt, RAG
          injects <em>retrieved background context</em>: only the transcript slice where gradient descent is
          explained, not the entire two-hour lecture.
        </p>
        <p>
          <strong>Definition:</strong> RAG augments generation at query time by retrieving relevant
          documents and supplying them alongside the user question.
        </p>
        <CodeBlock
          title="Grounded RAG prompt template"
          code={`You are a helpful assistant.
Answer the question ONLY from the provided context.
If the context is insufficient, just say you don't know.

{context}

Question: {question}`}
        />
      </Section>

      <Section id="architecture" title="How RAG works: the 4-step architecture">
        <p>
          RAG combines classic <strong>information retrieval</strong> with <strong>LLM text generation</strong>.
          Every production pipeline maps to four stages—online retrieval through offline indexing.
        </p>
        <FlowDiagram
          nodes={[
            { label: '1. Indexing', tone: 'ink' },
            { label: '2. Retrieval', tone: 'accent' },
            { label: '3. Augmentation', tone: 'warm' },
            { label: '4. Generation', tone: 'accent' },
          ]}
          caption="Query-time flow (indexing runs offline beforehand)"
        />

        <h3>Step 1 — Indexing (build the knowledge base)</h3>
        <DiagramFrame caption="Four sub-steps inside indexing">
          <ol>
            <li>
              <strong>Document ingestion</strong> — load PDFs, Notion exports, YouTube transcripts, S3
              buckets, or databases via document loaders.
            </li>
            <li>
              <strong>Text chunking</strong> — split large sources with RecursiveCharacterTextSplitter,
              SemanticChunker, or domain-specific splitters so chunks fit context windows and embed cleanly.
            </li>
            <li>
              <strong>Embedding generation</strong> — convert each chunk to a dense vector with the same
              model you will use at query time (OpenAI, Sentence Transformers, etc.).
            </li>
            <li>
              <strong>Vector store</strong> — persist embeddings plus text and metadata in FAISS, Chroma,
              Pinecone, Weaviate, Milvus, or Qdrant.
            </li>
          </ol>
        </DiagramFrame>

        <h3>Step 2 — Retrieval (real-time search)</h3>
        <p>When a user asks a question:</p>
        <ul>
          <li>Embed the query with the <em>same</em> embedding model used during indexing.</li>
          <li>Search the vector store (similarity, MMR, hybrid, or contextual compression).</li>
          <li>Rank candidates (cosine distance, cross-encoder reranking).</li>
          <li>Return the top <code>k</code> chunks (often 3–5) as context.</li>
        </ul>

        <h3>Step 3 — Augmentation</h3>
        <p>
          Merge the user question and retrieved chunks into one prompt via a template that forbids
          inventing facts outside the context.
        </p>

        <h3>Step 4 — Generation</h3>
        <p>
          The LLM reads the augmented prompt and answers using both parametric knowledge and the injected
          context, producing grounded responses with a clear “I don’t know” escape hatch.
        </p>

        <CodeBlock
          title="Minimal indexing + retrieval sketch"
          code={`from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([raw_text])

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

docs = retriever.invoke("What is gradient descent?")
context = "\\n\\n".join(d.page_content for d in docs)`}
        />
      </Section>

      <Section id="compare" title="How RAG solves the three LLM problems">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Concern</th>
              <th>Fine-tuning</th>
              <th>RAG</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Private data</td>
              <td>Can work if you retrain on private corpus—costly and slow to refresh.</td>
              <td>Index your own documents; answers cite retrieved chunks from your knowledge base.</td>
            </tr>
            <tr>
              <td>Fresh data</td>
              <td>Requires another training run when sources change.</td>
              <td>Embed new articles and insert them into the vector store—no weight update.</td>
            </tr>
            <tr>
              <td>Hallucination</td>
              <td>Can still hallucinate; harder to audit without retrieval traces.</td>
              <td>Explicit grounding + “say I don’t know” instructions sharply reduces fabrications.</td>
            </tr>
            <tr>
              <td>Cost &amp; skill</td>
              <td>GPU training, labeled datasets, ML engineers.</td>
              <td>Ingest → chunk → embed → store; leverage existing retriever components from the playlist.</td>
            </tr>
          </tbody>
        </table>
        <Callout type="tip" title="Next up">
          Video 15 implements this architecture end-to-end as <strong>YouTube Chat</strong>—a RAG app over
          video transcripts with a single LCEL chain. After that baseline, continue with{' '}
          <a href={`${import.meta.env.BASE_URL}advanced-rag`}>Advanced RAG Engineering</a> for chunking,
          hybrid search, reranking, evaluation and production patterns.
        </Callout>
      </Section>

      <DocPager path="/rag" />
    </article>
  )
}