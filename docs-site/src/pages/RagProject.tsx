import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'problem', label: 'YouTube Chat' },
  { id: 'plan', label: '4-step plan' },
  { id: 'indexing', label: 'Indexing code' },
  { id: 'lcel', label: 'LCEL chain' },
  { id: 'production', label: 'Production path' },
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
          The instructor builds each stage manually for clarity, then refactors everything into one
          LangChain Expression Language (LCEL) chain you can call with a single <code>.invoke()</code>.
        </p>
      </Section>

      <Section id="indexing" title="Code walkthrough: indexing through generation">
        <Callout type="info" title="Why youtube-transcript-api?">
          LangChain&apos;s YoutubeLoader can be flaky on some videos.{' '}
          <code>YouTubeTranscriptApi</code> proved more reliable in the course demos—pass the video ID and
          language code, then join caption lines into one string.
        </Callout>

        <CodeBlock
          title="Setup & transcript ingestion"
          code={`import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

os.environ["OPENAI_API_KEY"] = "sk-..."

video_id = "Gfr50f6ZBvo"  # example: long-form interview

try:
    transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
    transcript = " ".join(chunk["text"] for chunk in transcript_list)
except TranscriptsDisabled:
    print("No captions available for this video.")`}
        />

        <CodeBlock
          title="Chunking, embeddings, retriever"
          code={`from langchain.text_splitter import RecursiveCharacterTextSplitter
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
        />

        <CodeBlock
          title="Augmentation + generation (manual steps)"
          code={`from langchain_openai import ChatOpenAI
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
context_text = "\\n\\n".join(doc.page_content for doc in retrieved_docs)

final_prompt = prompt.invoke({"context": context_text, "question": question})
answer = llm.invoke(final_prompt)
print(answer.content)`}
        />
      </Section>

      <Section id="lcel" title="Refactor: one LCEL chain">
        <p>
          Instead of wiring retriever, formatter, prompt, and LLM by hand, compose a runnable graph with{' '}
          <code>RunnableParallel</code>, <code>RunnablePassthrough</code>, and{' '}
          <code>StrOutputParser</code>.
        </p>
        <CodeBlock
          title="main_chain.invoke(question)"
          code={`from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(retrieved_docs):
    return "\\n\\n".join(doc.page_content for doc in retrieved_docs)

parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

parser = StrOutputParser()
main_chain = parallel_chain | prompt | llm | parser

print(main_chain.invoke("Can you summarize the video in five bullet points?"))`}
        />
        <Callout type="tip" title="Runnable mental model">
          Each pipe stage is a Runnable—same interface whether it is a retriever, lambda, or chat model.
          That uniformity is what makes swapping retrievers or LLMs a one-line change later.
        </Callout>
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

      <DocPager path="/rag-project" />
    </article>
  )
}