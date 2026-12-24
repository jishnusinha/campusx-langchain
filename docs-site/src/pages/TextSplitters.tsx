import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'The index-card clerk' },
  { id: 'naive', label: 'Naive splitting fails' },
  { id: 'why', label: 'Why split?' },
  { id: 'length', label: 'CharacterTextSplitter' },
  { id: 'overlap', label: 'chunk_overlap' },
  { id: 'recursive', label: 'RecursiveCharacterTextSplitter' },
  { id: 'document', label: 'Language-aware splits' },
  { id: 'semantic', label: 'SemanticChunker' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'compare', label: 'Strategy table' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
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

      <Section id="story" title="Story: index cards, not whole textbooks">
        <p>
          After the loader finishes, you hold a stack of Documents: a poem, 23 PDF pages, 400 CSV
          rows. A student now asks a narrow question: &quot;What topics does week 3 of the
          deep-learning curriculum cover?&quot;
        </p>
        <p>
          If you hand the embedding model an entire PDF page, the resulting vector is a blur of every
          topic on that page. If you hand it a sentence cut in the middle of a word, the vector is
          noise. The <strong>text splitter</strong> is the clerk who copies each Document onto index
          cards: small enough to file, large enough to keep a complete idea, and stamped with the
          original metadata.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Loaded Documents', tone: 'ink' },
            { label: 'Splitter', tone: 'accent' },
            { label: 'Chunk list', tone: 'default' },
            { label: 'Ready to embed', tone: 'warm' },
          ]}
          caption="Splitters sit between loaders and vector stores. Each arrow is a change of unit size."
        />
      </Section>

      <Section id="naive" title="Naive failure: cut every 100 characters, mid-sentence">
        <p>
          The first instinct is to slice text like a ruler: every 100 characters, start a new chunk.
          Try it on a short curriculum sentence:
        </p>
        <CodeBlock
          title="A sentence the ruler will damage"
          language="text"
          code={`Convolutional networks learn spatial filters from images.`}
        />
        <p>
          With <code>chunk_size=20</code> and no respect for spaces, you might get fragments such as{' '}
          <code>Convolutional networ</code> and <code>ks learn spatial fi</code>. Those pieces cannot
          be embedded as ideas. A later retriever searching for &quot;convolutional networks&quot; may
          miss both halves.
        </p>
        <Callout type="warn" title="The real failure mode">
          Splitting mid-sentence (or mid-word) creates chunks that no longer mean what the original
          paragraph meant. Retrieval then returns broken evidence, and the LLM fills the gaps by
          guessing. Chunk boundaries are a quality decision, not a formatting detail.
        </Callout>
        <p>
          A second naive failure is the opposite extreme: skip splitting and embed each PDF page as
          one vector. The page may discuss Python setup, loss functions, and homework in one blob.
          The query about loss functions then matches weakly, because the page vector also encodes
          unrelated setup notes.
        </p>
      </Section>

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
        <Callout type="concept" title="Intuition">
          An embedding is a summary of whatever text you feed it. Feed it one idea and the summary is
          sharp. Feed it a chapter and the summary is a fog. Splitters exist to keep each vector
          about one idea, while still fitting model limits.
        </Callout>
        <h3>Two operations you will call constantly</h3>
        <ul>
          <li>
            <code>split_text(string)</code> returns a list of strings. Use it when you already hold
            raw text.
          </li>
          <li>
            <code>split_documents(docs)</code> returns a list of Documents. Metadata from the parent
            Document is copied onto every child chunk. Prefer this in RAG so page numbers survive.
          </li>
        </ul>
      </Section>

      <Section id="length" title="Length-based splitting">
        <p>
          <code>CharacterTextSplitter</code> is the simplest strategy: pick a fixed{' '}
          <code>chunk_size</code> (characters or tokens, depending on configuration) and walk the text
          from start to finish, cutting when the limit is reached.
        </p>
        <CodeBlock
          title="Split a string or loaded documents"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-text-splitters langchain-community

from langchain_text_splitters import CharacterTextSplitter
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
          classification="Continuation"
        />
        <p>
          The CampusX length-based script used the same idea on the curriculum PDF, with{' '}
          <code>chunk_size=200</code>, then printed <code>result[1].page_content</code> so you could
          see the second card in the pile.
        </p>
        <CodeBlock
          title="CampusX length_based.py pattern"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain langchain-community

from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("dl-curriculum.pdf")
docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator="",
)

result = splitter.split_documents(docs)
print(result[1].page_content)`}
          classification="Standalone — Offline"
        />
        <h3>Parameter rationale: chunk_size</h3>
        <p>
          <code>chunk_size</code> is the maximum length of one chunk, usually counted in characters
          unless you configure a token counter. Smaller values make sharper, more numerous chunks.
          Larger values keep more surrounding explanation together, at the cost of mixing topics.
        </p>
        <ul>
          <li>
            Teaching demos often use 100–300 so you can print every chunk and read it.
          </li>
          <li>
            Production prose RAG often starts around 500–1000 characters, then tunes against real
            questions.
          </li>
          <li>
            The right size depends on the embedding model, the typical question, and how dense the
            source text is. There is no universal magic number.
          </li>
        </ul>
        <Callout type="warn">
          Fast and easy—but blind to grammar. With <code>separator=""</code> you can slice mid-word. Use
          this for quick experiments, not as the default for production RAG on prose.
        </Callout>
        <p>
          After <code>split_documents</code>, each item is still a Document. If the parent page had{' '}
          <code>metadata[&quot;page&quot;] = 4</code>, every chunk carved from that page keeps{' '}
          <code>page: 4</code>. That is why RAG pipelines split Documents rather than bare strings.
        </p>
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
        <h3>Why overlap exists</h3>
        <p>
          Suppose a definition starts at the end of chunk 3 and finishes at the start of chunk 4.
          With zero overlap, a retriever that returns only chunk 3 shows a dangling half-sentence.
          With overlap, chunk 4 begins by repeating the tail of chunk 3, so the full definition is
          more likely to appear intact in at least one retrieved card.
        </p>
        <DiagramFrame caption="Overlap copies the tail of chunk N onto the head of chunk N+1">
          <FlowDiagram
            nodes={[
              { label: 'Chunk 1', tone: 'default' },
              { label: 'Shared tail', tone: 'accent' },
              { label: 'Chunk 2', tone: 'default' },
              { label: 'Shared tail', tone: 'accent' },
              { label: 'Chunk 3', tone: 'warm' },
            ]}
          />
        </DiagramFrame>
        <CodeBlock
          title="Tiny overlap walkthrough"
          language="text"
          code={`text = "ABCDEFGHIJ"
chunk_size = 4
chunk_overlap = 2

# Without overlap: ABCD | EFGH | IJ
# With overlap:    ABCD | CDEF | EFGH | GHIJ
# Each new chunk reuses the last 2 characters of the previous chunk.`}
        />
        <Callout type="tip" title="Overlap is insurance, not a substitute for good separators">
          Overlap reduces boundary damage. It does not repair mid-word cuts if you still split with{' '}
          <code>separator=&quot;&quot;</code>. Pair overlap with a structure-aware splitter.
        </Callout>
        <p>
          Cost check: overlap increases the number of chunks, embedding calls, and stored vectors.
          Doubling overlap does not double quality. Start near 10–20% and measure retrieval on real
          questions.
        </p>
      </Section>

      <Section id="recursive" title="RecursiveCharacterTextSplitter">
        <p>
          The workhorse for articles and PDF text. It respects a hierarchy of separators—by default{' '}
          <code>[&quot;\\n\\n&quot;, &quot;\\n&quot;, &quot; &quot;, &quot;&quot;]</code> (paragraphs → lines → words → characters).
        </p>
        <ol>
          <li>Try splitting on paragraphs.</li>
          <li>Any piece still over <code>chunk_size</code>? Split that piece on newlines, then spaces.</li>
          <li>Merge small adjacent pieces back up to (but not above) <code>chunk_size</code>.</li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: 'Try \\n\\n', tone: 'ink' },
            { label: 'Else \\n', tone: 'default' },
            { label: 'Else space', tone: 'accent' },
            { label: 'Else characters', tone: 'warm' },
          ]}
          caption="Recursive means: if a piece is still too big, retry with a finer separator"
        />
        <CodeBlock
          title="Recommended default for general text"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-text-splitters

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)
chunks = splitter.split_text(article_text)
print(len(chunks))`}
          classification="Continuation"
        />
        <p>
          The CampusX structure demo used a two-paragraph space-exploration passage and{' '}
          <code>chunk_size=500</code>. Because the whole sample fit under 500 characters, the splitter
          returned a single chunk. That is a useful dry-run result: if the text is already smaller
          than <code>chunk_size</code>, splitting is a no-op.
        </p>
        <CodeBlock
          title="CampusX text_structure_based.py"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain

from langchain.text_splitter import RecursiveCharacterTextSplitter

text = """
Space exploration has led to incredible scientific discoveries. From landing on the Moon to exploring Mars, humanity continues to push the boundaries of what's possible beyond our planet.

These missions have not only expanded our knowledge of the universe but have also contributed to advancements in technology here on Earth. Satellite communications, GPS, and even certain medical imaging techniques trace their roots back to innovations driven by space programs.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)
print(len(chunks))
print(chunks)`}
          classification="Standalone — Offline"
        />
        <Callout type="tip">
          For most RAG on prose, start here. Tune <code>chunk_size</code> to your embedding model and
          typical query length before trying exotic strategies.
        </Callout>
        <h3>What &quot;merge back up&quot; means</h3>
        <p>
          After splitting on paragraphs, you may have many tiny pieces. The splitter then walks those
          pieces and glues neighbors together until adding the next piece would exceed{' '}
          <code>chunk_size</code>. The goal is chunks that are as large as allowed, without crossing
          the limit. That packing step is why recursive splitting usually beats naive fixed windows
          on real articles.
        </p>
      </Section>

      <Section id="document" title="Document-structure-based splitting">
        <p>
          Plain recursive splitting ignores syntax. For Python, Markdown, or HTML, use{' '}
          <code>RecursiveCharacterTextSplitter.from_language(...)</code> with language-specific
          separators—e.g. <code>\\nclass </code>, <code>\\ndef </code> for Python; headings and fences for
          Markdown.
        </p>
        <CodeBlock
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-text-splitters

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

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
          classification="Continuation"
        />
        <p>
          The CampusX Python demo split a small <code>Student</code> class. A good chunk keeps{' '}
          <code>__init__</code> or <code>is_passing</code> together. A bad chunk starts in the middle
          of a method body. Language-aware separators exist so function and class boundaries stay
          intact whenever <code>chunk_size</code> allows it.
        </p>
        <CodeBlock
          title="CampusX python_code_splitting.py (excerpt)"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain

from langchain.text_splitter import RecursiveCharacterTextSplitter, Language

text = """
class Student:
    def __init__(self, name, age, grade):
        self.name = name
        self.age = age
        self.grade = grade

    def get_details(self):
        return self.name

    def is_passing(self):
        return self.grade >= 6.0
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300,
    chunk_overlap=0,
)
chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[1])`}
          classification="Standalone — Offline"
        />
        <p>
          The Markdown demo used a README-style project page and <code>chunk_size=200</code>. Headings
          such as <code>## Features</code> are preferred cut points, so a chunk is more likely to be
          one section rather than half of two sections.
        </p>
        <Callout type="info" title="Intuition">
          Prose splitters look for blank lines. Code splitters look for <code>class</code> and{' '}
          <code>def</code>. Markdown splitters look for headings. Match the splitter to the document
          grammar, the same way you match a loader to the file type.
        </Callout>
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
        <FlowDiagram
          nodes={[
            { label: 'Sentences', tone: 'ink' },
            { label: 'Embed each', tone: 'default' },
            { label: 'Similarity drop?', tone: 'accent' },
            { label: 'New chunk', tone: 'warm' },
          ]}
          caption="A sharp drop in consecutive-sentence similarity is treated as a topic boundary"
        />
        <CodeBlock
          title="Requires OpenAI (or other) embeddings"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install python-dotenv langchain-experimental langchain-openai

from dotenv import load_dotenv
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
          classification="Continuation"
        />
        <p>
          The CampusX sample paragraph deliberately jumps from farming, to the IPL, to terrorism.
          Length-based splitting would happily keep those topics together if they fit in{' '}
          <code>chunk_size</code>. Semantic chunking tries to cut where the subject changes.
        </p>
        <CodeBlock
          title="CampusX mixed-topic sample"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

sample = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. The sun was bright, and the air smelled of earth and fresh grass. The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.

Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in cities and villages. When such attacks happen, they leave behind pain and sadness. To fight terrorism, we need strong laws, alert security forces, and support from people who care about peace and safety.
"""

docs = text_splitter.create_documents([sample])
print(len(docs))
print(docs)`}
          classification="Continuation"
        />
        <h3>Parameter rationale: breakpoint_threshold_amount</h3>
        <p>
          With <code>breakpoint_threshold_type=&quot;standard_deviation&quot;</code>, the amount
          controls how unusual a similarity drop must be before a cut is made. The current lesson
          snippet uses <code>1</code>. The original notebook used <code>3</code>, which is stricter:
          only more dramatic topic jumps create boundaries. Lower values cut more often and produce
          more chunks. Higher values cut less often and keep longer passages together.
        </p>
        <Callout type="warn">
          Still experimental—boundaries are not always clean in practice. Treat it as a research lever, not
          the default until you validate on your corpus.
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry run: watch a chunk list appear">
        <p>
          Use a tiny string so every intermediate list is readable. Imagine this article fragment:
        </p>
        <CodeBlock
          title="Toy article"
          language="text"
          code={`CNNs learn filters.

They scan images.

RNNs read sequences.`}
        />
        <p>
          Run <code>RecursiveCharacterTextSplitter(chunk_size=30, chunk_overlap=0)</code> in your
          head:
        </p>
        <ol>
          <li>
            Split on blank lines / paragraphs. You get three short paragraphs, each under 30
            characters.
          </li>
          <li>
            No piece exceeds <code>chunk_size</code>, so the splitter does not need newlines or
            spaces.
          </li>
          <li>
            Merge neighbors while the combined length stays ≤ 30. &quot;CNNs learn filters.&quot; plus
            &quot;They scan images.&quot; may pack into one chunk if the joiner and lengths allow it.
            &quot;RNNs read sequences.&quot; starts a new idea and may land in the next chunk.
          </li>
        </ol>
        <p>
          Exact packing depends on how the splitter joins pieces, so always print the real list:
        </p>
        <CodeBlock
          title="Print the intermediate chunk list"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

chunks = splitter.split_text(article_text)
for i, chunk in enumerate(chunks):
    print(i, len(chunk), repr(chunk))`}
          classification="Continuation"
        />
        <p>
          When you switch to <code>split_documents</code>, print metadata too:
        </p>
        <CodeBlock
          title="Chunks keep parent metadata"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

chunks = splitter.split_documents(docs)
print(len(docs), "pages ->", len(chunks), "chunks")
print(chunks[0].metadata)
print(chunks[0].page_content)`}
          classification="Continuation"
        />
        <Callout type="practice" title="What a healthy dry run looks like">
          You should see more chunks than pages, each chunk shorter than or near{' '}
          <code>chunk_size</code>, readable sentences, and metadata that still names the source PDF
          and page. If chunks are 100 characters of sliced words, your separator is wrong.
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

      <Section id="misconceptions" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;Smaller chunks are always better.&quot;</strong> Tiny chunks lose surrounding
            explanation. A definition split from its example becomes harder to retrieve and harder to
            answer from.
          </li>
          <li>
            <strong>&quot;chunk_size is a word count.&quot;</strong> In the default splitters it is a
            character count, unless you plug in a token length function.
          </li>
          <li>
            <strong>&quot;Overlap duplicates the whole corpus for no reason.&quot;</strong> Overlap
            repeats only the boundary region so a cut sentence can still appear intact.
          </li>
          <li>
            <strong>&quot;split_text and split_documents are interchangeable in RAG.&quot;</strong>{' '}
            <code>split_text</code> drops metadata. Use <code>split_documents</code> when citations
            matter.
          </li>
          <li>
            <strong>&quot;SemanticChunker replaces recursive splitting everywhere.&quot;</strong> It
            costs embedding calls and is still experimental. Start with recursive splitting on prose.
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
              <td>Chunks end mid-word</td>
              <td>
                <code>separator=&quot;&quot;</code> or a size smaller than a typical word
              </td>
              <td>
                Switch to <code>RecursiveCharacterTextSplitter</code> and raise{' '}
                <code>chunk_size</code>.
              </td>
            </tr>
            <tr>
              <td>One giant chunk remains</td>
              <td>
                Text has no separators the splitter recognizes, or <code>chunk_size</code> is larger
                than the document
              </td>
              <td>Print <code>len(text)</code>. Add overlap only after size is sensible.</td>
            </tr>
            <tr>
              <td>Hundreds of tiny chunks</td>
              <td>
                <code>chunk_size</code> too small, or overlap almost as large as size
              </td>
              <td>
                Keep <code>chunk_overlap</code> well below <code>chunk_size</code>, typically 10–20%.
              </td>
            </tr>
            <tr>
              <td>Lost page numbers after splitting</td>
              <td>
                You called <code>split_text</code> on joined page strings
              </td>
              <td>
                Call <code>split_documents(docs)</code> on the loader output.
              </td>
            </tr>
            <tr>
              <td>
                <code>ImportError</code> for splitters
              </td>
              <td>Package moved across LangChain versions</td>
              <td>
                Try <code>langchain_text_splitters</code> first; older notebooks used{' '}
                <code>langchain.text_splitter</code>.
              </td>
            </tr>
            <tr>
              <td>SemanticChunker fails</td>
              <td>Missing API key, embeddings extra, or experimental package</td>
              <td>
                Install <code>langchain_experimental</code> and <code>langchain_openai</code>, then
                load <code>.env</code>.
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — See a mid-word cut">
          Split the string <code>Convolutional networks learn spatial filters from images.</code> with{' '}
          <code>CharacterTextSplitter(chunk_size=20, chunk_overlap=0, separator=&quot;&quot;)</code>.
          Print every chunk. Where did grammar break?
        </Callout>
        <Callout type="info" title="Solution 1">
          You will see 20-character slices that ignore spaces, so words such as
          &quot;networks&quot; can be cut in half. That is the naive failure: length without a
          separator is blind to language.
        </Callout>

        <Callout type="exercise" title="Exercise 2 — Add overlap">
          Using <code>chunk_size=500</code>, choose a <code>chunk_overlap</code> in the 10–20% rule of
          thumb. Explain what the next chunk repeats.
        </Callout>
        <Callout type="info" title="Solution 2">
          10–20% of 500 is 50–100. If you pick 50, the next chunk begins with the last 50 characters
          of the previous chunk, which helps when a sentence straddles the boundary.
        </Callout>

        <Callout type="exercise" title="Exercise 3 — Keep PDF metadata">
          Load <code>dl-curriculum.pdf</code>, split with{' '}
          <code>RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)</code> via{' '}
          <code>split_documents</code>, and print <code>chunks[0].metadata</code>. What survived from
          the loader?
        </Callout>
        <Callout type="info" title="Solution 3">
          You should still see <code>source</code> and <code>page</code> (and usually{' '}
          <code>total_pages</code>). <code>split_documents</code> copies parent metadata onto each
          child chunk so retrieval can cite the original page.
        </Callout>

        <Callout type="exercise" title="Exercise 4 — Pick a splitter">
          You must chunk (a) a blog article, (b) a Python file, and (c) a paragraph that jumps from
          farming to cricket. Which splitter do you start with in each case?
        </Callout>
        <Callout type="info" title="Solution 4">
          (a) <code>RecursiveCharacterTextSplitter</code>. (b){' '}
          <code>RecursiveCharacterTextSplitter.from_language(Language.PYTHON)</code>. (c) Try{' '}
          <code>SemanticChunker</code> after you have a recursive baseline, because the failure is a
          topic jump inside one paragraph.
        </Callout>
      </Section>

      <DocPager path="/text-splitters" />
    </article>
  )
}
