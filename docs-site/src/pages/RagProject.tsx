import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'
import { UnderstandPython } from '../dsa-with-python/components'

const toc = [
  { id: 'story', label: 'The three-hour podcast' },
  { id: 'problem', label: 'YouTube Chat' },
  { id: 'naive', label: 'Naive failures' },
  { id: 'plan', label: '4-step plan' },
  { id: 'indexing', label: 'Indexing code' },
  { id: 'lcel', label: 'LCEL chain' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'production', label: 'Production path' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function RagProject() {
  return (
    <article className="doc">
      <DocHero
        kicker="Video 15 · RAG Applications"
        title="RAG Project: YouTube Chat"
        subtitle="Chat in real time with any captioned YouTube video—ask about a three-hour podcast, request a five-bullet summary, or clear a concept—without watching the full upload."
        toc={toc}
      />

      <Section id="story" title="Story: you have 12 minutes, the podcast has 3 hours">
        <p>
          A teammate drops a YouTube link: a long interview. You need one fact—“Is nuclear fusion
          discussed?”—and a five-bullet summary before standup. Watching at 2× still costs more than
          an hour. Asking a generic chatbot is faster, and also untrustworthy: the model never heard
          this upload.
        </p>
        <p>
          YouTube Chat is the first full RAG application in the playlist. The knowledge base is one
          video’s captions. The architecture is the same four-step loop from Video 14. The new work
          is wiring YouTube transcripts into that loop, then collapsing the manual steps into one
          LCEL chain.
        </p>
      </Section>

      <Section id="problem" title="Problem statement: YouTube Chat">
        <p>
          The goal is a practical RAG system in LangChain that grounds every answer in a video&apos;s
          transcript. Deployment can take many shapes; the playlist walks the core pipeline in Colab first,
          then discusses richer UIs.
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Chrome extension',
              body: 'Chat panel beside the player—best UX, needs HTML/CSS/JS around the same RAG backend.',
            },
            {
              title: 'Streamlit site',
              body: 'Paste a URL, open a chat window—fast way to demo for teammates.',
            },
            {
              title: 'Colab notebook',
              body: 'Focus purely on retrieval quality before investing in interface polish.',
            },
          ]}
        />
        <p>
          <strong>Intuition.</strong> Treat the transcript as a tiny private library. Indexing builds
          the catalog. A question is a search. The LLM is a librarian who may only quote from the
          books the search returned. The UI—extension, Streamlit, or Colab—is a window onto that
          same librarian.
        </p>
      </Section>

      <Section id="naive" title="What fails if you skip RAG">
        <p>
          <strong>Paste the whole transcript.</strong> A two-hour podcast often becomes 100,000+
          characters. That can overflow the context window, inflate cost, and bury the one fusion
          mention under small talk.
        </p>
        <p>
          <strong>Ask the model about the video title.</strong> The model may recall a different
          interview with a similar guest, or invent a plausible summary. You cannot audit the claim
          against captions you never supplied.
        </p>
        <p>
          <strong>Keyword-search the captions yourself.</strong> Searching “fusion” misses a stretch
          where the guest said “joining light nuclei.” Embedding search is what makes YouTube Chat
          useful on spoken language.
        </p>
        <Callout type="warn" title="Watch out">
          Videos without captions have no transcript to index. The pipeline must fail loudly in that
          case, which is why the ingestion code catches <code>TranscriptsDisabled</code>.
        </Callout>
      </Section>

      <Section id="plan" title="Plan of action: standard 4-step RAG">
        <FlowDiagram
          nodes={[
            { label: 'Fetch & chunk transcript', tone: 'ink' },
            { label: 'Embed → FAISS', tone: 'accent' },
            { label: 'Retrieve on question', tone: 'warm' },
            { label: 'Prompt + LLM answer', tone: 'accent' },
          ]}
          caption="Same architecture as Video 14—now with YouTube as the data source"
        />
        <p>
          Follow the arrows in order. The first arrow is offline: captions become chunks, chunks
          become vectors in FAISS. The second arrow is online: a question becomes a vector and
          returns the nearest chunks. The third arrow fills the prompt and asks the LLM. Nothing in
          the later stages can recover a transcript that never entered FAISS.
        </p>
        <p>
          The instructor builds each stage manually for clarity, then refactors everything into one
          LangChain Expression Language (LCEL) chain you can call with a single <code>.invoke()</code>.
        </p>
      </Section>

      <Section id="indexing" title="Code walkthrough: indexing through generation">
        <p>
          Progressive complexity: first load captions, then chunk, then embed into FAISS, then
          retrieve, then generate. Print after every stage. The intermediate values are the lesson.
        </p>

        <h3>1. Load the API key from the environment</h3>
        <p>
          OpenAI clients read <code>OPENAI_API_KEY</code> from the process environment. Put the key
          in a local <code>.env</code> file or export it in the shell. Keep secrets out of notebooks
          you might commit or share.
        </p>
        <CodeBlock
          title="Environment setup (run once)"
          language="bash"
          code={`# .env  (never commit this file)
# OPENAI_API_KEY=your-key-here

# macOS / Linux
export OPENAI_API_KEY="your-key-here"

# Windows PowerShell
$env:OPENAI_API_KEY="your-key-here"`}
        />

        <Callout type="info" title="Why youtube-transcript-api?">
          LangChain&apos;s YoutubeLoader can be flaky on some videos.{' '}
          <code>YouTubeTranscriptApi</code> proved more reliable in the course demos—pass the video ID and
          language code, then join caption lines into one string.
        </Callout>

        <h3>2. Fetch captions and join them into one transcript</h3>
        <CodeBlock
          title="Setup & transcript ingestion"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install python-dotenv youtube-transcript-api

import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

load_dotenv()
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("Set OPENAI_API_KEY in the environment or a local .env file.")

video_id = "Gfr50f6ZBvo"  # example: long-form interview

try:
    transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
    transcript_parts = []
    for chunk in transcript_list:
        transcript_parts.append(chunk["text"])
    transcript = " ".join(transcript_parts)
except TranscriptsDisabled:
    print("No captions available for this video.")`}
          classification="Standalone — Offline"
        />
        <p>
          <code>video_id</code> is the string after <code>v=</code> in a YouTube URL, not the full
          link. <code>get_transcript</code> returns a list of caption cues. Each cue is a dict with
          keys such as <code>text</code>, <code>start</code>, and <code>duration</code>. The join
          keeps only <code>text</code> and inserts a space between cues so “gradient” at the end of
          one line and “descent” at the start of the next stay two words.
        </p>
        <CodeBlock
          title="Intermediate value after the join"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

# transcript_list (shape)
# [
#   {"text": "the following is a conversation with", "start": 0.08, "duration": 3.2},
#   {"text": "demis hassabis", "start": 3.28, "duration": 1.4},
#   ...
# ]

# transcript (one string)
# "the following is a conversation with demis hassabis ..."

print(type(transcript_list), len(transcript_list))  # list, hundreds or thousands of cues
print(type(transcript), len(transcript))            # str, tens of thousands of characters`}
          classification="Continuation"
        />
        <p>
          If captions are disabled, the <code>except</code> branch runs and <code>transcript</code>{' '}
          is never created. Stop there. Chunking an undefined name would crash later with a less
          helpful error.
        </p>

        <h3>3. Chunk the transcript</h3>
        <CodeBlock
          title="Chunking, embeddings, retriever"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain langchain-openai langchain-community

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([transcript])
# ~2-hour podcast → on the order of 150–170 chunks

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)`}
          classification="Continuation"
        />
        <p>
          <code>create_documents([transcript])</code> takes a list of strings and returns a list of{' '}
          <code>Document</code> objects. Each Document’s <code>page_content</code> is at most about
          1000 characters. The splitter tries paragraph breaks first, then sentences, then words, so
          a chunk rarely starts mid-token. Overlap of 200 means the tail of chunk <em>i</em> reappears
          at the head of chunk <em>i+1</em>, which protects definitions that sit on a boundary.
        </p>
        <p>
          <strong>Why 1000 / 200 / k=4?</strong> Spoken captions have weak punctuation, so a 1000
          character window is a practical “paragraph.” Overlap of 20% is the course default. Four
          retrieved chunks usually cover a definition plus a nearby example without flooding a
          mini-model prompt. A two-hour podcast landing near 150–170 chunks is a sanity check: if you
          print <code>len(chunks)</code> and see 4 or 4,000, the splitter settings or the join step
          went wrong.
        </p>
        <CodeBlock
          title="Intermediate value after chunking"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

print(len(chunks))                 # e.g. 162
print(chunks[0].page_content[:120])
# "the following is a conversation with demis hassabis ..."
print(len(chunks[0].page_content)) # <= ~1000`}
          classification="Continuation"
        />

        <h3>4. Embed chunks and build FAISS</h3>
        <p>
          <code>OpenAIEmbeddings</code> calls the embedding API once per chunk (batched under the
          hood) and returns a vector, typically 1536 floats for <code>text-embedding-3-small</code>.{' '}
          <code>FAISS.from_documents</code> stores those vectors in a local similarity index and
          keeps a parallel map from index id → original Document. FAISS is in-process: no server,
          perfect for Colab, rebuilt if the notebook restarts unless you persist the index.
        </p>
        <p>
          <code>as_retriever</code> wraps the store as a Runnable. <code>search_type="similarity"</code>{' '}
          ranks by nearest neighbor. <code>{'search_kwargs={"k": 4}'}</code> caps the result list at
          four Documents.
        </p>

        <h3>5. Retrieve, format, prompt, generate — by hand</h3>
        <CodeBlock
          title="Augmentation + generation (manual steps)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-openai langchain-core

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

prompt = PromptTemplate(
    template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}

Question: {question}
""",
    input_variables=["context", "question"],
)

question = "Is nuclear fusion discussed in this video?"
retrieved_docs = retriever.invoke(question)
context_parts = []
for doc in retrieved_docs:
    context_parts.append(doc.page_content)
context_text = "\\n\\n".join(context_parts)

final_prompt = prompt.invoke({"context": context_text, "question": question})
answer = llm.invoke(final_prompt)
print(answer.content)`}
          classification="Continuation"
        />
        <p>
          <code>retriever.invoke(question)</code> embeds the question with the same embedding model,
          searches FAISS, and returns <code>list[Document]</code>. It does not return a string. The
          join with <code>&quot;\\n\\n&quot;</code> is mandatory: the prompt needs readable text, and
          the blank line keeps chunk boundaries visible. <code>prompt.invoke</code> fills the
          template and returns a <code>PromptValue</code>. <code>llm.invoke</code> returns an{' '}
          <code>AIMessage</code>; <code>.content</code> is the answer string.
        </p>
        <p>
          <strong>Parameter rationale.</strong> <code>gpt-4o-mini</code> is inexpensive enough for
          Colab experiments and strong enough to follow a grounding instruction.{' '}
          <code>temperature=0.2</code> keeps answers close to the transcript. Zero is even stricter;
          0.2 leaves a little fluency for summaries.
        </p>
        <CodeBlock
          title="Intermediate values on the fusion question"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

# retrieved_docs: 4 Document objects
# retrieved_docs[0].page_content ≈ "...fusion is interesting but we are focused on..."
# retrieved_docs[1].page_content ≈ "...the energy problem and nuclear..."
# (exact wording depends on the video)

print(len(retrieved_docs))  # 4
print(context_text[:200])   # first chunk, blank line, start of second chunk

# final_prompt.to_string() contains the instruction, the four chunks, and the question
# answer.content ≈ "Yes. The transcript mentions ... "   OR   "I don't know."`}
          classification="Continuation"
        />
      </Section>

      <Section id="lcel" title="Refactor: one LCEL chain">
        <p>
          Instead of wiring retriever, formatter, prompt, and LLM by hand, compose a runnable graph with{' '}
          <code>RunnableParallel</code>, <code>RunnablePassthrough</code>, and{' '}
          <code>StrOutputParser</code>.
        </p>
        <p>
          The manual path needed two inputs at prompt time: <code>context</code> and{' '}
          <code>question</code>. Retrieval produces context; the user already typed the question.{' '}
          <code>RunnableParallel</code> builds that dict in one shot.
        </p>
        <CodeBlock
          title="main_chain.invoke(question)"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(retrieved_docs):
    context_parts = []
    for doc in retrieved_docs:
        context_parts.append(doc.page_content)
    return "\\n\\n".join(context_parts)

parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

parser = StrOutputParser()
main_chain = parallel_chain | prompt | llm | parser

print(main_chain.invoke("Can you summarize the video in five bullet points?"))`}
          classification="Continuation"
        />
        <UnderstandPython decoderId="pipe" repoId="document-formatting">
          format_docs joins Document.page_content values. RunnableParallel builds context and
          question. RunnablePassthrough keeps the original question for the prompt.
        </UnderstandPython>
        <Callout type="tip" title="Runnable mental model">
          Each pipe stage is a Runnable—same interface whether it is a retriever, lambda, or chat model.
          That uniformity is what makes swapping retrievers or LLMs a one-line change later.
        </Callout>

        <h3>What <code>format_docs</code> does</h3>
        <p>
          <code>format_docs</code> is the same join as the manual walkthrough, wrapped so LCEL can
          call it. Input: <code>list[Document]</code>. Output: one string. Without this lambda, the
          prompt would receive Document objects and fail or stringify them poorly.
        </p>

        <h3>What <code>RunnableParallel</code> does</h3>
        <p>
          The chain is invoked with a single string, the question. Parallel sends that same string
          down two branches:
        </p>
        <ul>
          <li>
            <code>context</code>: <code>retriever | RunnableLambda(format_docs)</code> — retrieve,
            then join.
          </li>
          <li>
            <code>question</code>: <code>RunnablePassthrough()</code> — return the input unchanged.
          </li>
        </ul>
        <p>
          The output is a dict with exactly the keys <code>PromptTemplate</code> declared in{' '}
          <code>input_variables</code>.
        </p>

        <h3>What the full LCEL chain does</h3>
        <p>
          Read <code>parallel_chain | prompt | llm | parser</code> left to right. Parallel builds{' '}
          <code>{'{'}context, question{'}'}</code>. The prompt fills the template. The LLM returns an{' '}
          <code>AIMessage</code>. <code>StrOutputParser</code> extracts <code>.content</code> so{' '}
          <code>invoke</code> returns a plain string you can print.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'question str', tone: 'ink' },
            { label: 'RunnableParallel', tone: 'accent' },
            { label: 'prompt', tone: 'default' },
            { label: 'llm', tone: 'warm' },
            { label: 'StrOutputParser', tone: 'accent' },
          ]}
          caption="One invoke: retrieve+format in parallel with passthrough, then generate"
        />

        <CodeBlock
          title="Intermediate values inside the LCEL chain"
          code={`# Classification: Standalone — Offline
# Install: No external packages required.

question = "Can you summarize the video in five bullet points?"

# After retriever.invoke(question)
# [Document(page_content="..."), Document(...), Document(...), Document(...)]

# After format_docs
# "<chunk0>\\n\\n<chunk1>\\n\\n<chunk2>\\n\\n<chunk3>"

# After parallel_chain.invoke(question)
# {
#   "context": "<chunk0>\\n\\n<chunk1>\\n\\n<chunk2>\\n\\n<chunk3>",
#   "question": "Can you summarize the video in five bullet points?",
# }

# After prompt.invoke(...)
# PromptValue whose string starts with "You are a helpful assistant."

# After llm.invoke(...)
# AIMessage(content="- bullet one\\n- bullet two\\n...")

# After parser.invoke(...)
# "- bullet one\\n- bullet two\\n..."`}
          classification="Standalone — Offline"
        />
        <Callout type="info" title="Summary questions still retrieve only k chunks">
          “Summarize the video” is a hard query for top-k similarity: no single chunk represents a
          three-hour interview. The prototype still returns four nearest chunks. Production systems
          add map-reduce summarization or a larger retrieval budget. Notice the limitation now so
          the later Advanced RAG chapters have a concrete motive.
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry run: from video ID to printed answer">
        <DiagramFrame caption="Manual path versus LCEL path">
          <ol>
            <li>Set <code>OPENAI_API_KEY</code> in the environment; confirm it is non-empty.</li>
            <li>
              Fetch captions for <code>Gfr50f6ZBvo</code> → list of cue dicts → joined{' '}
              <code>transcript</code> string.
            </li>
            <li>
              Split with size 1000 / overlap 200 → about 150–170 Documents.
            </li>
            <li>Embed with <code>text-embedding-3-small</code> → FAISS index.</li>
            <li>
              Question “Is nuclear fusion discussed in this video?” → 4 Documents →{' '}
              <code>context_text</code>.
            </li>
            <li>Fill the prompt → <code>gpt-4o-mini</code> → grounded yes/no with evidence, or “I don’t know.”</li>
            <li>
              LCEL equivalent: <code>main_chain.invoke(question)</code> performs steps 5–6 and
              returns a string.
            </li>
          </ol>
        </DiagramFrame>
        <p>
          Print checklist after a first successful run: <code>len(transcript)</code> is large,{' '}
          <code>len(chunks)</code> is near 150–170 for a two-hour video,{' '}
          <code>len(retrieved_docs)</code> is 4, <code>context_text</code> contains transcript
          language, and the answer does not mention facts absent from those four chunks.
        </p>
      </Section>

      <Section id="production" title="Seven lanes toward production RAG">
        <p>
          The Colab prototype is intentionally simple. The playlist outlines how teams harden similar apps:
        </p>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Layer</th>
              <th>Prototype</th>
              <th>Production upgrade</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>UI</td>
              <td>Notebook cells</td>
              <td>Streamlit or browser extension beside YouTube</td>
            </tr>
            <tr>
              <td>Evaluation</td>
              <td>Eyeball answers</td>
              <td>RAGAS (faithfulness, context precision/recall) + LangSmith traces</td>
            </tr>
            <tr>
              <td>Indexing</td>
              <td>Raw auto-captions, fixed splits, local FAISS</td>
              <td>Cleaned transcripts, semantic chunking, managed vector DB (Pinecone, etc.)</td>
            </tr>
            <tr>
              <td>Retrieval</td>
              <td>Top-k similarity</td>
              <td>Query rewriting, hybrid search, MMR, reranking, contextual compression</td>
            </tr>
            <tr>
              <td>Augmentation</td>
              <td>Static template</td>
              <td>Citation-ready prompts, context trimming for long videos</td>
            </tr>
            <tr>
              <td>Generation</td>
              <td>Plain text answer</td>
              <td>Timestamp citations, guardrails against off-topic replies</td>
            </tr>
            <tr>
              <td>System design</td>
              <td>Text-only Q&amp;A</td>
              <td>Multimodal RAG, agentic RAG with tools, personalized memory</td>
            </tr>
          </tbody>
        </table>
        <Callout type="tip" title="Continue after the playlist project">
          The YouTube Chat baseline is the starting point. The 28-chapter{' '}
          <a href={`${import.meta.env.BASE_URL}advanced-rag`}>Advanced RAG Engineering</a> curriculum
          shows how to add hybrid retrieval, citations, evaluation and production serving.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Common misconceptions">
        <ul>
          <li>
            <strong>“The video ID can be the full URL.”</strong> Pass only the ID, for example{' '}
            <code>Gfr50f6ZBvo</code>.
          </li>
          <li>
            <strong>“<code>retriever.invoke</code> returns the answer.”</strong> It returns Documents.
            The LLM still has to generate.
          </li>
          <li>
            <strong>“LCEL is a different algorithm.”</strong> The LCEL chain is the same retrieve →
            format → prompt → generate path, expressed as Runnables.
          </li>
          <li>
            <strong>“k=4 chunks can summarize a whole podcast.”</strong> Top-k retrieval answers
            local questions well. Global summaries need a different strategy.
          </li>
          <li>
            <strong>“FAISS remembers the index after Colab disconnects.”</strong> Persist the index
            if you need it tomorrow; a fresh runtime starts empty.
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
              <td>
                <code>TranscriptsDisabled</code> or empty list
              </td>
              <td>No captions, or wrong language code</td>
              <td>Pick a captioned video; try <code>languages=["en"]</code> first</td>
            </tr>
            <tr>
              <td>Authentication error from OpenAI</td>
              <td>
                <code>OPENAI_API_KEY</code> missing in this process
              </td>
              <td>Load <code>.env</code>, restart the kernel, print whether the variable is set</td>
            </tr>
            <tr>
              <td>
                <code>len(chunks)</code> is tiny
              </td>
              <td>Join step failed or transcript is a short clip</td>
              <td>Print <code>len(transcript)</code> before splitting</td>
            </tr>
            <tr>
              <td>Prompt error about missing <code>context</code></td>
              <td>
                Parallel dict keys do not match <code>input_variables</code>
              </td>
              <td>
                Keep the keys <code>context</code> and <code>question</code>
              </td>
            </tr>
            <tr>
              <td>Answer is a generic video summary</td>
              <td>Context never reached the model</td>
              <td>
                Print <code>parallel_chain.invoke(question)</code> and confirm transcript text
              </td>
            </tr>
            <tr>
              <td>
                <code>YouTubeTranscriptApi.get_transcript</code> missing
              </td>
              <td>Newer library versions renamed the fetch API</td>
              <td>Pin the course version, or adapt the one fetch call and keep the join</td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Predict the join">
          Two caption cues are <code>{'{"text": "learning"}'}</code> and{' '}
          <code>{'{"text": "rate"}'}</code>. What string does{' '}
          <code>&quot; &quot;.join(...)</code> produce, and why does the space matter?
        </Callout>
        <p>
          <strong>Solution.</strong> <code>learning rate</code>. Without the space the splitter and
          the embedding model would see <code>learningrate</code>, a different token sequence from
          the spoken phrase.
        </p>
        <Callout type="exercise" title="Exercise 2 — Trace RunnableParallel">
          You call <code>parallel_chain.invoke(&quot;Who is the guest?&quot;)</code>. What are the
          two keys in the output dict, and which branch ran the retriever?
        </Callout>
        <p>
          <strong>Solution.</strong> Keys are <code>context</code> and <code>question</code>. Only
          the <code>context</code> branch runs <code>retriever | format_docs</code>. The{' '}
          <code>question</code> branch is <code>RunnablePassthrough</code> and returns{' '}
          <code>&quot;Who is the guest?&quot;</code> unchanged.
        </p>
        <Callout type="exercise" title="Exercise 3 — Change k and inspect">
          Set <code>{'search_kwargs={"k": 1}'}</code> and ask the fusion question. What
          intermediate value shrinks, and what risk appears in the answer?
        </Callout>
        <p>
          <strong>Solution.</strong> <code>retrieved_docs</code> now has length 1, so{' '}
          <code>context_text</code> is a single chunk. If that chunk only alludes to fusion, the
          model may say “I don’t know” or miss a clearer mention that would have been the second
          neighbor. Raising k restores recall and can add noise.
        </p>
      </Section>

      <DocPager path="/rag-project" />
    </article>
  )
}
