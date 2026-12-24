import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'The CampusX question' },
  { id: 'why-rag', label: 'Why RAG?' },
  { id: 'naive', label: 'Naive failures' },
  { id: 'fine-tuning', label: 'Fine-tuning' },
  { id: 'icl-to-rag', label: 'From ICL to RAG' },
  { id: 'architecture', label: '4-step architecture' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'compare', label: 'RAG vs fine-tuning' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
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

      <Section id="story" title="Story: the question ChatGPT cannot honestly answer">
        <p>
          Picture a student who just finished a CampusX lecture on gradient descent. She opens ChatGPT
          and types: <em>&quot;On learnwith.campusx.in, how did the instructor explain the learning
          rate?&quot;</em> The model writes a fluent paragraph. Some of it sounds right. None of it is
          guaranteed to match the actual video, because that lecture never lived inside the
          model&apos;s training data.
        </p>
        <p>
          This page is the theory chapter that sits between Videos 10–13 (loaders, splitters, vector
          stores, retrievers) and Video 15 (YouTube Chat). Those earlier videos taught the mechanical
          parts. Here you learn <em>why</em> they exist and how they snap into one architecture called
          Retrieval-Augmented Generation, or RAG.
        </p>
        <Callout type="info" title="Playlist recap">
          Videos 10–13 already covered the four mechanical building blocks: document loaders, text
          splitters, vector stores, and retrievers. This page explains <em>why</em> those pieces exist
          and how they snap together into one architecture.
        </Callout>
      </Section>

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
        <p>
          <strong>Intuition.</strong> Think of parametric knowledge as a closed-book exam. The model
          answers from memory. RAG turns the exam into an open-book exam: before answering, the system
          looks up the relevant pages, then writes from those pages. The model still reasons and
          phrases the answer. The facts come from a store you control.
        </p>
      </Section>

      <Section id="naive" title="What the naive approaches get wrong">
        <p>
          Before RAG, teams usually try one of three shortcuts. Each one fails in a predictable way.
        </p>
        <h3>Naive 1 — paste the whole source into the prompt</h3>
        <p>
          A two-hour lecture transcript can be tens of thousands of tokens. Dumping all of it into
          every question is slow, expensive, and often worse: the model must hunt through irrelevant
          minutes of speech. Context windows also have hard limits. When the transcript does not fit,
          the request fails or silently truncates.
        </p>
        <h3>Naive 2 — keyword search, then paste the hits</h3>
        <p>
          Searching for the exact words “learning rate” misses the slice where the instructor said
          “how big a step we take downhill.” Meaning-based retrieval (embeddings) is what Videos 12
          and 13 already built. RAG is the architecture that uses that retrieval at answer time.
        </p>
        <h3>Naive 3 — retrain the model on your corpus</h3>
        <p>
          Fine-tuning can teach style and domain language. It is a poor way to keep a living document
          set current. The next section walks that path so you can see why RAG is the default for
          private, changing knowledge.
        </p>
        <Callout type="warn" title="Watch out">
          A confident paragraph is not evidence that the model read your lecture. Without retrieval,
          you cannot point to the transcript slice that justified the answer.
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
        <p>
          Read the arrows as a one-way pipeline. You first gather labeled examples (the prompt and the
          desired answer). Then you pick a training method: full SFT updates many weights; LoRA and
          QLoRA train small adapter matrices so the job fits on cheaper GPUs. Training and evaluation
          produce a new checkpoint. Deployment replaces the old weights with that checkpoint. Every
          later document change sends you back to the start of the same pipeline.
        </p>
        <p>
          <strong>Parameter rationale.</strong> SFT is the right tool when you need a new behavior:
          a support tone, a JSON schema, a classification label. LoRA is the usual production choice
          when you cannot afford to retrain every parameter. None of those knobs solve “the wiki
          changed this morning.” Weight updates are the wrong unit of refresh for facts that live in
          documents.
        </p>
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
          Progressive complexity looks like this. First you prompt with instructions only. Then you
          add a few worked examples (few-shot ICL). Then you add a short passage you pasted by hand.
          RAG automates that last step: a retriever chooses the passage, and a prompt template places
          it next to the question.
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
          language="text"
          classification="Illustrative Excerpt"
        />
        <p>
          Each line is an operation. The first line sets the role. The second line is the grounding
          rule: the model may use only the retrieved text. The third line is the escape hatch that
          reduces hallucination when retrieval missed. <code>{'{context}'}</code> is filled with the
          joined chunks. <code>{'{question}'}</code> is the user&apos;s original query. The two
          placeholders stay separate so you can swap retrievers without rewriting the instructions.
        </p>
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
        <p>
          The arrows hide a timing split. Indexing runs offline, once per document change: load,
          chunk, embed, store. Retrieval, augmentation, and generation run online, once per user
          question. The first arrow therefore means “the knowledge base is ready.” The later arrows
          mean “this question now has chunks, a filled prompt, and an answer.”
        </p>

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
        <p>
          Ingestion produces raw text. Chunking cuts that text into retrieval units. Embedding turns
          each unit into a vector. The vector store keeps the vector, the original text, and metadata
          (source, page, timestamp) together so retrieval can return readable Documents, not naked
          numbers.
        </p>

        <h3>Step 2 — Retrieval (real-time search)</h3>
        <p>When a user asks a question:</p>
        <ul>
          <li>Embed the query with the <em>same</em> embedding model used during indexing.</li>
          <li>Search the vector store (similarity, MMR, hybrid, or contextual compression).</li>
          <li>Rank candidates (cosine distance, cross-encoder reranking).</li>
          <li>Return the top <code>k</code> chunks (often 3–5) as context.</li>
        </ul>
        <p>
          <strong>Parameter rationale.</strong> <code>k</code> is a tradeoff. Too small and the answer
          misses a supporting sentence. Too large and the prompt fills with near-duplicates, which
          raises cost and can distract the model. Start with 3–5 for lecture Q&amp;A. Similarity
          search returns the nearest neighbors. MMR (maximal marginal relevance) prefers a diverse
          set so four chunks do not all repeat the same paragraph. Hybrid search mixes keyword and
          vector scores when exact names matter. Contextual compression trims each hit down to the
          sentences that actually match the query.
        </p>

        <h3>Step 3 — Augmentation</h3>
        <p>
          Merge the user question and retrieved chunks into one prompt via a template that forbids
          inventing facts outside the context.
        </p>
        <p>
          Augmentation is string assembly, not magic. You join the <code>page_content</code> of each
          retrieved Document, drop that string into <code>{'{context}'}</code>, and keep the user
          question in <code>{'{question}'}</code>. If you skip the join, the prompt receives Python
          objects instead of readable text.
        </p>

        <h3>Step 4 — Generation</h3>
        <p>
          The LLM reads the augmented prompt and answers using both parametric knowledge and the injected
          context, producing grounded responses with a clear “I don’t know” escape hatch.
        </p>
        <p>
          Temperature belongs near zero for factual Q&amp;A so the model stays close to the context.
          A higher temperature is more useful for brainstorming, where invention is the point.
        </p>

        <CodeBlock
          title="Minimal indexing + retrieval sketch"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain langchain-openai langchain-community

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([raw_text])

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

docs = retriever.invoke("What is gradient descent?")
context = "\\n\\n".join(d.page_content for d in docs)`}
          classification="Continuation"
        />
        <p>
          Walk the sketch line by line. <code>chunk_size=1000</code> targets roughly a short
          paragraph, large enough to keep a definition intact and small enough to embed cleanly.{' '}
          <code>chunk_overlap=200</code> repeats 200 characters across neighboring chunks so a
          sentence that straddles a cut still appears in full somewhere.{' '}
          <code>create_documents</code> wraps each slice as a LangChain <code>Document</code>.{' '}
          <code>text-embedding-3-small</code> is the course default: cheaper than the large embedding
          model and accurate enough for lecture search. <code>FAISS.from_documents</code> embeds every
          chunk and builds a local similarity index. <code>as_retriever</code> exposes that index as
          a Runnable. <code>retriever.invoke</code> returns up to four Documents. The join turns those
          Documents into the <code>context</code> string the prompt expects.
        </p>
        <Callout type="tip" title="Same embedding model on both sides">
          Index-time and query-time embeddings must come from the same model. Mixing models puts
          vectors in incompatible spaces, so “nearest neighbor” stops meaning “similar meaning.”
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry run: one question through all four stages">
        <p>
          Use a toy lecture so you can see intermediate values. The numbers below are illustrative,
          sized like a real run, so you can check your own prints against the same shapes.
        </p>
        <CodeBlock
          title="Illustrative intermediate values"
          code={`# After ingestion
raw_text length ≈ 48_000 characters  # one lecture transcript

# After chunking (chunk_size=1000, overlap=200)
len(chunks) ≈ 60
chunks[0].page_content[:80] == "Welcome back. Today we talk about gradient descent..."

# After FAISS indexing
vector_store index holds 60 vectors + 60 Document texts

# Query
question = "What is gradient descent?"

# retriever.invoke(question)  →  list of 4 Documents
docs[0].page_content == "Gradient descent updates weights by stepping opposite the gradient..."
docs[1].page_content == "The learning rate controls how large each step is..."
docs[2].page_content == "If the step is too large, the loss can bounce and diverge..."
docs[3].page_content == "We stop when the gradient is near zero or after N epochs..."

# After join
context starts with docs[0].page_content, then a blank line, then docs[1]...

# After generation (grounded)
"Gradient descent updates parameters by moving opposite the gradient.
 The learning rate sets the step size. Too large a step can diverge."`}
          language="text"
          classification="Illustrative Excerpt"
        />
        <p>
          Notice what retrieval did <em>not</em> return: the welcome message, the homework reminder,
          the closing credits. Those chunks sat farther from the query vector. Generation then wrote
          only from the four retrieved slices. If the student had asked “What is photosynthesis?”,
          the same index would still return four nearest lecture chunks—and a well-written prompt
          would answer “I don’t know,” because those chunks would not contain the topic.
        </p>
        <DiagramFrame caption="Dry-run arrows for the gradient-descent question">
          <ol>
            <li>Question text → embedding model → query vector.</li>
            <li>Query vector → FAISS similarity search → four Documents.</li>
            <li>Four Documents → join → context string.</li>
            <li>Context + question → prompt template → chat model → grounded answer.</li>
          </ol>
        </DiagramFrame>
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
        <p>
          Fine-tuning and RAG also combine. A team may fine-tune for tone and citation style, then
          still retrieve live documents at query time. Treat them as complementary tools with
          different refresh cycles: weights change rarely; the index changes whenever the source
          changes.
        </p>
        <Callout type="tip" title="Next up">
          Video 15 implements this architecture end-to-end as <strong>YouTube Chat</strong>—a RAG app over
          video transcripts with a single LCEL chain. After that baseline, continue with{' '}
          <a href={`${import.meta.env.BASE_URL}advanced-rag`}>Advanced RAG Engineering</a> for chunking,
          hybrid search, reranking, evaluation and production patterns.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Common misconceptions">
        <ul>
          <li>
            <strong>“RAG trains the model on my PDFs.”</strong> Indexing writes vectors to a store.
            The chat model weights stay frozen.
          </li>
          <li>
            <strong>“If I retrieve, the model cannot hallucinate.”</strong> Retrieval reduces the
            chance. The model can still ignore the context unless the prompt and evaluation keep it
            honest.
          </li>
          <li>
            <strong>“Bigger k is always better.”</strong> Extra chunks add noise and cost. Measure
            answer quality as you raise k.
          </li>
          <li>
            <strong>“Any embedding model will do at query time.”</strong> Query and document vectors
            must share one embedding model and, ideally, one version.
          </li>
          <li>
            <strong>“Fine-tuning is obsolete.”</strong> Fine-tuning still wins for style, format, and
            tasks that need new behavior rather than new facts.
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
              <td>Answers ignore the lecture</td>
              <td>Prompt never received context, or the join step was skipped</td>
              <td>Print <code>docs</code> and the filled prompt before calling the LLM</td>
            </tr>
            <tr>
              <td>Relevant chunk never appears</td>
              <td>Chunk too large, overlap too small, or k too small</td>
              <td>Inspect nearest neighbors; try smaller chunks or MMR</td>
            </tr>
            <tr>
              <td>Similarity scores look random</td>
              <td>Different embedding models at index and query time</td>
              <td>Rebuild the index with the query-time model</td>
            </tr>
            <tr>
              <td>Model invents a citation</td>
              <td>No “I don’t know” rule, or temperature too high</td>
              <td>Tighten the template and set temperature near 0</td>
            </tr>
            <tr>
              <td>New lecture is invisible</td>
              <td>Index was built once and never updated</td>
              <td>Chunk, embed, and add the new documents to the store</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Name the stage">
          A teammate embeds a user question and searches FAISS. Which of the four RAG stages is
          running, and which stage already happened offline?
        </Callout>
        <p>
          <strong>Solution.</strong> Embedding the question and searching FAISS is Step 2, retrieval.
          Indexing (load, chunk, embed documents, store) already ran offline. Augmentation and
          generation have not started until the retrieved chunks are placed in a prompt.
        </p>
        <Callout type="exercise" title="Exercise 2 — Choose the refresh strategy">
          CampusX publishes a new lecture every week. Should the team fine-tune the chat model each
          week, or update the vector index? Why?
        </Callout>
        <p>
          <strong>Solution.</strong> Update the vector index. The new facts live in a document.
          Chunk, embed, and insert. Fine-tuning would spend GPU time to bake last week’s lecture into
          weights, then repeat the spend next week. Fine-tuning remains useful if the product also
          needs a new answering style.
        </p>
        <Callout type="exercise" title="Exercise 3 — Predict the dry-run failure">
          The prompt template says “Answer ONLY from the provided context,” but the code calls{' '}
          <code>llm.invoke(question)</code> with the raw user string. What will you observe?
        </Callout>
        <p>
          <strong>Solution.</strong> The model answers from parametric memory. Retrieval may have
          run, but augmentation never happened, so the lecture never entered the prompt. Print the
          actual LLM input; it should contain both context and question.
        </p>
      </Section>

      <DocPager path="/rag" />
    </article>
  )
}
