import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'why', label: 'Why split?' },
  { id: 'length', label: 'CharacterTextSplitter' },
  { id: 'overlap', label: 'chunk_overlap' },
  { id: 'recursive', label: 'RecursiveCharacterTextSplitter' },
  { id: 'document', label: 'Language-aware splits' },
  { id: 'semantic', label: 'SemanticChunker' },
  { id: 'compare', label: 'Strategy table' },
]

export default function TextSplitters() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Video 11 · RAG Pipeline"
        title="Text Splitters"
        subtitle="Embedding models and LLMs work on finite context windows. Text splitters break books, PDFs, and HTML into chunks that fit those limits—while preserving as much structure and meaning as your use case allows."
        toc={toc}
      />

      <Section id="why" title="Why text splitting matters">
        <p>
          <strong>Text splitting</strong> (chunking) turns large sources into smaller pieces. For RAG, that
          decision shapes retrieval quality as much as your embedding model does.
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Context limits',
              body: 'LLMs and embedders cap input size. Splitting lets you process material that exceeds a single window.',
            },
            {
              title: 'Sharper embeddings',
              body: 'Short, focused chunks produce vectors that represent one idea—better than one blob for an entire book.',
            },
            {
              title: 'Better search hits',
              body: 'Users see the exact paragraph they need, not a noisy full document.',
            },
            {
              title: 'Safer summarization',
              body: 'Smaller units reduce topic drift and hallucination on long inputs.',
            },
          ]}
        />
        <FlowDiagram
          nodes={[
            { label: 'Documents', tone: 'ink' },
            { label: 'Splitter', tone: 'accent' },
            { label: 'Chunks', tone: 'default' },
            { label: 'Embed & index', tone: 'warm' },
          ]}
          caption="Loaders produce Documents; splitters produce index-ready chunks"
        />
      </Section>

      <Section id="length" title="Length-based splitting">
        <p>
          <code>CharacterTextSplitter</code> is the simplest strategy: pick a fixed{' '}
          <code>chunk_size</code> (characters or tokens, depending on configuration) and walk the text
          from start to finish, cutting when the limit is reached.
        </p>
        <CodeBlock
          title="Split a string or loaded documents"
          code={`from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separator="",
)

result = splitter.split_text(long_string)

loader = PyPDFLoader("dl-curriculum.pdf")
docs = loader.load()
chunks = splitter.split_documents(docs)  # list[Document]`}
        />
        <Callout type="warn">
          Fast and easy—but blind to grammar. With <code>separator=""</code> you can slice mid-word. Use
          this for quick experiments, not as the default for production RAG on prose.
        </Callout>
      </Section>

      <Section id="overlap" title="chunk_overlap">
        <p>
          <code>chunk_overlap</code> is how many characters the <em>next</em> chunk repeats from the end
          of the previous one. Overlap preserves sentences that would otherwise be cut in half at a
          boundary.
        </p>
        <ul>
          <li>Higher overlap → more context preserved, more chunks, more compute.</li>
          <li>
            Rule of thumb for RAG: <strong>10–20%</strong> of <code>chunk_size</code> (e.g. 50–100 when{' '}
            <code>chunk_size=500</code>).
          </li>
        </ul>
      </Section>

      <Section id="recursive" title="RecursiveCharacterTextSplitter">
        <p>
          The workhorse for articles and PDF text. It respects a hierarchy of separators—by default{' '}
          <code>["\\n\\n", "\\n", " ", ""]</code> (paragraphs → lines → words → characters).
        </p>
        <ol>
          <li>Try splitting on paragraphs.</li>
          <li>Any piece still over <code>chunk_size</code>? Split that piece on newlines, then spaces.</li>
          <li>Merge small adjacent pieces back up to (but not above) <code>chunk_size</code>.</li>
        </ol>
        <CodeBlock
          title="Recommended default for general text"
          code={`from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)
chunks = splitter.split_text(article_text)
print(len(chunks))`}
        />
        <Callout type="tip">
          For most RAG on prose, start here. Tune <code>chunk_size</code> to your embedding model and
          typical query length before trying exotic strategies.
        </Callout>
      </Section>

      <Section id="document" title="Document-structure-based splitting">
        <p>
          Plain recursive splitting ignores syntax. For Python, Markdown, or HTML, use{' '}
          <code>RecursiveCharacterTextSplitter.from_language(...)</code> with language-specific
          separators—e.g. <code>\\nclass </code>, <code>\\ndef </code> for Python; headings and fences for
          Markdown.
        </p>
        <CodeBlock
          code={`from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

py_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=0,
)
py_chunks = py_splitter.split_text(python_source)

md_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=200,
    chunk_overlap=0,
)
md_chunks = md_splitter.split_text(markdown_text)`}
        />
      </Section>

      <Section id="semantic" title="SemanticChunker (experimental)">
        <p>
          When a single paragraph jumps topics—agriculture, then IPL cricket—length and newline heuristics
          may keep unrelated ideas in one chunk, hurting retrieval.{' '}
          <code>SemanticChunker</code> (in <code>langchain_experimental</code>) splits when{' '}
          <strong>meaning</strong> shifts.
        </p>
        <ol>
          <li>Split into sentences.</li>
          <li>Embed each sentence.</li>
          <li>Measure cosine similarity between consecutive sentences.</li>
          <li>When similarity drops sharply (threshold types: standard deviation, percentile, etc.), start a new chunk.</li>
        </ol>
        <CodeBlock
          title="Requires OpenAI (or other) embeddings"
          code={`from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

load_dotenv()

text_splitter = SemanticChunker(
    OpenAIEmbeddings(),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1,
)
docs = text_splitter.create_documents([mixed_topic_paragraph])
print(len(docs))`}
        />
        <Callout type="warn">
          Still experimental—boundaries are not always clean in practice. Treat it as a research lever, not
          the default until you validate on your corpus.
        </Callout>
      </Section>

      <Section id="compare" title="Strategy comparison">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Class</th>
              <th>Best for</th>
              <th>Trade-offs</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Length-based</td>
              <td>
                <code>CharacterTextSplitter</code>
              </td>
              <td>Quick tests</td>
              <td>Fast; may break mid-sentence</td>
            </tr>
            <tr>
              <td>Text structure</td>
              <td>
                <code>RecursiveCharacterTextSplitter</code>
              </td>
              <td>Articles, PDFs, general prose</td>
              <td>Best default; respects paragraphs</td>
            </tr>
            <tr>
              <td>Document structure</td>
              <td>
                <code>from_language(...)</code>
              </td>
              <td>Code, Markdown, HTML</td>
              <td>Respects syntax and headings</td>
            </tr>
            <tr>
              <td>Semantic meaning</td>
              <td>
                <code>SemanticChunker</code>
              </td>
              <td>Multi-topic unstructured text</td>
              <td>Embedding cost; experimental quality</td>
            </tr>
          </tbody>
        </table>
        <Callout type="info">
          Examples:{' '}
          <a
            href="https://github.com/campusx-official/langchain-text-splitters"
            target="_blank"
            rel="noreferrer"
          >
            campusx-official/langchain-text-splitters
          </a>
        </Callout>
        <Callout type="tip" title="Go further">
          Token-aware, heading-aware, semantic and sentence-window chunking — including from-scratch
          NumPy walkthroughs and library splitters — are covered in{' '}
          <a href={`${import.meta.env.BASE_URL}advanced-rag/indexing`}>Advanced RAG Module B</a>.
        </Callout>
      </Section>

      <DocPager path="/text-splitters" />
    </article>
  )
}