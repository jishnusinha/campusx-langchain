import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

const toc = [
  { id: 'story', label: 'The library desk' },
  { id: 'naive', label: 'Naive loading fails' },
  { id: 'rag', label: 'RAG context' },
  { id: 'document', label: 'Document objects' },
  { id: 'text', label: 'TextLoader' },
  { id: 'pdf', label: 'PyPDFLoader' },
  { id: 'directory', label: 'DirectoryLoader' },
  { id: 'lazy', label: 'load vs lazy_load' },
  { id: 'web', label: 'WebBaseLoader' },
  { id: 'csv', label: 'CSVLoader' },
  { id: 'dry-run', label: 'Dry run' },
  { id: 'more', label: 'More loaders' },
  { id: 'misconceptions', label: 'Misconceptions' },
  { id: 'troubleshooting', label: 'Troubleshooting' },
  { id: 'exercises', label: 'Exercises' },
]

export default function DocumentLoaders() {
  return (
    <article>
      <DocHero
        kicker="CampusX · Video 10 · RAG Pipeline"
        title="Document Loaders"
        subtitle="Document loaders are the front door of Retrieval-Augmented Generation: they read PDFs, text files, folders, web pages, and spreadsheets—and normalize everything into LangChain Document objects your splitters and vector stores can consume."
        toc={toc}
      />

      <Section id="story" title="Story: the library desk before the search">
        <p>
          Picture a campus library. A student walks in and asks, &quot;What does this deep-learning
          curriculum say about CNNs?&quot; Before anyone can search, a clerk at the front desk has to
          fetch the right books, photocopy the readable pages, and stamp each sheet with a source
          label: which file, which page, which website.
        </p>
        <p>
          That clerk is a <strong>document loader</strong>. Loaders do not answer the question. They
          do not split a book into paragraphs, and they do not decide which page is relevant. Their
          job is narrower and more important: turn messy sources into a uniform pile of{' '}
          <code>Document</code> objects that the rest of the RAG pipeline can trust.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Raw source', tone: 'ink' },
            { label: 'Loader reads', tone: 'accent' },
            { label: 'Document list', tone: 'default' },
            { label: 'Splitter next', tone: 'warm' },
          ]}
          caption="A loader converts files into Documents; later stages search those Documents"
        />
        <Callout type="concept" title="What you will be able to do">
          After this lesson you should be able to load a poem, a multi-page PDF, a folder of books, a
          web page, and a CSV; print the intermediate <code>Document</code> fields; and explain why a
          23-page PDF becomes 23 Documents rather than one giant string.
        </Callout>
      </Section>

      <Section id="naive" title="Naive failure: open the PDF and dump the whole file">
        <p>
          A beginner often writes this first:
        </p>
        <CodeBlock
          title="Naive PDF handling"
          code={`# Classification: Standalone — Offline
# Install: No external packages required.

# This looks simple. It is the wrong shape for RAG.
with open("dl-curriculum.pdf", "rb") as f:
    raw = f.read()

text = raw.decode("latin-1", errors="ignore")
print(text[:200])  # binary noise, not curriculum text`}
          classification="Standalone — Offline"
        />
        <p>Three things go wrong immediately:</p>
        <ol>
          <li>
            A PDF is a binary layout format. Decoding bytes as text does not extract the sentences a
            human sees on the page.
          </li>
          <li>
            Even if you paste extracted text into one Python string, you lose page numbers. Later you
            cannot cite &quot;page 7&quot; when the model answers.
          </li>
          <li>
            A whole textbook as one string is too large to embed well and too large to stuff into a
            prompt. Retrieval needs smaller, labeled units.
          </li>
        </ol>
        <Callout type="warn" title="The real failure mode">
          Loading a whole PDF as one string feels convenient. Splitters then have no page metadata,
          retrievers cannot filter by source, and the LLM receives a blob instead of a citable
          passage. Loaders exist so every later stage receives text <em>plus provenance</em>.
        </Callout>
      </Section>

      <Section id="rag" title="Where loaders sit in RAG">
        <p>
          Standard chat models do not know your private emails, today&apos;s news, or company wikis.{' '}
          <strong>RAG (Retrieval-Augmented Generation)</strong> connects an LLM to an external knowledge
          base: retrieve relevant chunks for a question, inject them into the prompt, then generate a
          grounded answer.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Document loaders', tone: 'accent' },
            { label: 'Text splitters', tone: 'default' },
            { label: 'Vector store', tone: 'default' },
            { label: 'Retriever', tone: 'warm' },
          ]}
          caption="Four core RAG components—the loader is step one. Arrows mean: each stage consumes the previous stage's output."
        />
        <p>
          Read the arrows left to right. Loaders produce Documents. Splitters cut those Documents into
          chunks. The vector store embeds and stores the chunks. The retriever later picks the chunks
          that match a user question. If the loader step is sloppy, every later arrow inherits the
          mess.
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Up-to-date answers',
              body: 'Index fresh documents without retraining the model.',
            },
            {
              title: 'Privacy',
              body: 'Keep confidential files in your infrastructure instead of pasting them into a public chat UI.',
            },
            {
              title: 'No hard context ceiling',
              body: 'Store huge corpora externally; retrieve only what fits the prompt window per query.',
            },
          ]}
        />
        <Callout type="info" title="Intuition">
          Think of a loader as a photocopier with a stamp. The photocopier extracts readable text. The
          stamp records where that text came from. Search happens later, on the stamped copies.
        </Callout>
      </Section>

      <Section id="document" title="The Document object">
        <p>
          Loaders live mainly in <code>langchain_community.document_loaders</code>. Every loader returns a{' '}
          <strong>list of Documents</strong> (<code>list[Document]</code>), even when the source is a
          single file.
        </p>
        <ul>
          <li>
            <code>page_content</code> — extracted text (or serialized row data for CSV).
          </li>
          <li>
            <code>metadata</code> — provenance: source path, page number, row index, HTTP URL, etc.
          </li>
        </ul>
        <p>
          A Document is a small Python object. After <code>loader.load()</code>, inspect both fields
          before you split or embed anything:
        </p>
        <CodeBlock
          title="What a Document looks like"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.documents import Document

doc = Document(
    page_content="Beneath the sun or floodlight's gleam,",
    metadata={"source": "cricket.txt"},
)

print(doc.page_content)  # the text the model will eventually read
print(doc.metadata)      # the stamp: where this text came from`}
          classification="Standalone — Offline"
        />
        <DiagramFrame caption="One Document = readable text + a metadata dictionary">
          <FlowDiagram
            nodes={[
              { label: 'page_content', tone: 'accent' },
              { label: 'metadata', tone: 'warm' },
              { label: 'list[Document]', tone: 'default' },
            ]}
          />
        </DiagramFrame>
        <Callout type="info">
          You can pipe <code>docs[0].page_content</code> straight into <code>prompt | model | parser</code>{' '}
          to summarize a loaded file—loaders are Runnables-friendly inputs even before you build a full RAG
          stack.
        </Callout>
        <p>
          Why a list, even for one file? Because the same interface must also handle 23 PDF pages, 400
          CSV rows, or a folder of books. Downstream code always loops over <code>docs</code>. That
          uniformity is the whole point of the loader abstraction.
        </p>
      </Section>

      <Section id="text" title="TextLoader">
        <p>
          Loads a plain <code>.txt</code> file into a <strong>single</strong> Document—poems, chat logs,
          transcripts, or code snippets. Specify encoding when files are not ASCII.
        </p>
        <p>
          In the CampusX demo, <code>cricket.txt</code> is a poem. The first lines look like this:
        </p>
        <CodeBlock
          title="cricket.txt (opening lines)"
          language="text"
          code={`Beneath the sun or floodlight's gleam,
Cricket lives like a waking dream.
A field of green, a willowed sound,
Where legends rise and tales are found.`}
        />
        <CodeBlock
          title="cricket.txt"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

from langchain_community.document_loaders import TextLoader

loader = TextLoader("cricket.txt", encoding="utf-8")
docs = loader.load()

print(type(docs))       # list
print(len(docs))        # 1
print(docs[0].page_content)
print(docs[0].metadata)  # {'source': 'cricket.txt'}`}
          classification="Standalone — Offline"
        />
        <h3>What each line does</h3>
        <ol>
          <li>
            <code>TextLoader(...)</code> only records the path and encoding. The file is still unread.
          </li>
          <li>
            <code>loader.load()</code> opens the file, reads every character into one string, and wraps
            that string in a Document.
          </li>
          <li>
            <code>len(docs) == 1</code> because a text file has no built-in page breaks that this loader
            respects. The whole poem is one Document.
          </li>
          <li>
            <code>docs[0].metadata</code> stores <code>{"{'source': 'cricket.txt'}"}</code> so later
            citations can name the file.
          </li>
        </ol>
        <Callout type="tip" title="Why encoding=&quot;utf-8&quot;?">
          Poems and notes often contain curly quotes, accented names, or emoji. UTF-8 is the safe
          default. If you omit encoding and the file is not the platform default, Python raises{' '}
          <code>UnicodeDecodeError</code> and the loader never returns a Document.
        </Callout>
        <p>
          The original lesson then summarized the poem with a chain. That is a useful sanity check:
          if the loader extracted real text, the model can talk about it.
        </p>
        <CodeBlock
          title="Sanity check: summarize the loaded poem"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-community langchain-openai langchain-core python-dotenv
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()
prompt = PromptTemplate(
    template="Write a summary for the following poem - \\n {poem}",
    input_variables=["poem"],
)
parser = StrOutputParser()

loader = TextLoader("cricket.txt", encoding="utf-8")
docs = loader.load()

chain = prompt | model | parser
print(chain.invoke({"poem": docs[0].page_content}))`}
          classification="Standalone — API Required"
        />
      </Section>

      <Section id="pdf" title="PyPDFLoader">
        <p>
          Reads <strong>text-based</strong> PDFs page by page. A 23-page curriculum PDF yields 23
          Documents—one per page—with shared metadata such as <code>page</code>,{' '}
          <code>total_pages</code>, and <code>source</code>.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'dl-curriculum.pdf', tone: 'ink' },
            { label: 'PyPDFLoader', tone: 'accent' },
            { label: '23 Documents', tone: 'default' },
            { label: 'page metadata', tone: 'warm' },
          ]}
          caption="Each PDF page becomes its own Document. The arrow is extraction, not search."
        />
        <CodeBlock
          title="Page-by-page PDF"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

# pip install pypdf
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("dl-curriculum.pdf")
docs = loader.load()

print(len(docs))  # e.g. 23
print(docs[0].page_content[:200])
print(docs[0].metadata)`}
          classification="Standalone — Offline"
        />
        <h3>Intermediate objects after load()</h3>
        <p>
          After a successful load of the 23-page curriculum, the list looks conceptually like this.
          Exact page text depends on the PDF; the shape does not:
        </p>
        <CodeBlock
          title="Shape of docs after PyPDFLoader.load()"
          language="text"
          code={`docs[0] = Document(
    page_content="<text extracted from page 1>",
    metadata={"source": "dl-curriculum.pdf", "page": 0, "total_pages": 23, ...},
)
docs[1] = Document(
    page_content="<text extracted from page 2>",
    metadata={"source": "dl-curriculum.pdf", "page": 1, "total_pages": 23, ...},
)
# ...
# len(docs) == 23`}
        />
        <p>
          Notice that <code>page</code> is often 0-indexed in metadata. Page 1 of the PDF may appear as{' '}
          <code>page: 0</code>. When you cite a page to a user, add 1 or print the metadata and check.
        </p>
        <Callout type="warn" title="Scanned or complex PDFs">
          PyPDF uses <code>pypdf</code> under the hood—it struggles with scanned images and messy layouts.
          Consider <code>PDFPlumberLoader</code> (tables), <code>UnstructuredPDFLoader</code> / Textract
          (scans), or <code>PyMuPDFLoader</code> when structure matters.
        </Callout>
        <Callout type="mistake" title="Naive alternative">
          Joining all 23 pages into one string throws away the page stamp. Keep the list of Documents
          until a later stage has a reason to merge them.
        </Callout>
      </Section>

      <Section id="directory" title="DirectoryLoader">
        <p>
          Batch-load a folder: point at a path, filter with <code>glob</code>, and choose which loader
          class to apply per matching file.
        </p>
        <CodeBlock
          title="Many PDFs in books/"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path="books",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
)
docs = loader.load()
print(len(docs))  # sum of pages across all PDFs`}
          classification="Standalone — Offline"
        />
        <p>
          Useful <code>glob</code> patterns: <code>**/*.txt</code> (recursive), <code>data/*.csv</code>
          , or <code>**/*</code> for everything (use carefully).
        </p>
        <h3>Parameter rationale</h3>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>What it controls</th>
              <th>Why you set it</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <code>path</code>
              </td>
              <td>Folder to walk</td>
              <td>The loader only sees files under this directory.</td>
            </tr>
            <tr>
              <td>
                <code>glob</code>
              </td>
              <td>Which filenames match</td>
              <td>
                <code>*.pdf</code> ignores notes and images. <code>**/*.txt</code> also walks
                subfolders.
              </td>
            </tr>
            <tr>
              <td>
                <code>loader_cls</code>
              </td>
              <td>How each matching file is read</td>
              <td>
                PDFs need <code>PyPDFLoader</code>. Text files need <code>TextLoader</code>. Mixing
                types without the right class produces empty or broken Documents.
              </td>
            </tr>
          </tbody>
        </table>
        <p>
          If <code>books/</code> holds two PDFs of 10 and 13 pages, <code>len(docs)</code> is 23, not
          2. DirectoryLoader concatenates the per-file Document lists. Each Document still carries its
          own <code>source</code> path, so you can tell which book a page came from.
        </p>
      </Section>

      <Section id="lazy" title="load() vs lazy_load()">
        <p>
          Eager <code>load()</code> pulls every Document into memory upfront—fine for small sets. Large
          corpora (thousands of pages) should use <code>lazy_load()</code>, a generator that yields one
          Document at a time for streaming pipelines.
        </p>
        <table className="compare-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>Behavior</th>
              <th>Returns</th>
              <th>Best when</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <code>load()</code>
              </td>
              <td>Eager—all at once</td>
              <td>
                <code>list[Document]</code>
              </td>
              <td>Small batches; you need the full list immediately</td>
            </tr>
            <tr>
              <td>
                <code>lazy_load()</code>
              </td>
              <td>On-demand streaming</td>
              <td>Generator of Documents</td>
              <td>Large folders; low RAM; incremental indexing</td>
            </tr>
          </tbody>
        </table>
        <CodeBlock
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

docs = loader.lazy_load()
for document in docs:
    print(document.metadata)`}
          classification="Continuation"
        />
        <p>
          The original DirectoryLoader demo used <code>lazy_load()</code> and printed metadata for
          each page as it arrived. That loop is the dry run: you watch Documents appear one by one
          instead of waiting for a giant list.
        </p>
        <Callout type="info" title="Generator reminder">
          A generator can be consumed only once. If you write <code>docs = loader.lazy_load()</code>{' '}
          and loop twice, the second loop prints nothing. Call <code>lazy_load()</code> again, or
          switch to <code>load()</code> if you truly need the full list.
        </Callout>
      </Section>

      <Section id="web" title="WebBaseLoader">
        <p>
          Fetches static HTML pages (blogs, news, product listings) via <code>requests</code> and strips
          tags with BeautifulSoup. Pass one URL or a list for one Document per page.
        </p>
        <CodeBlock
          title="Single URL"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

from langchain_community.document_loaders import WebBaseLoader

url = "https://example.com/product/macbook-air-m2"
loader = WebBaseLoader(url)
docs = loader.load()

# Chain example: Q&A on page text
# chain = prompt | model | parser
# chain.invoke({"context": docs[0].page_content, "question": "..."})`}
          classification="Standalone — Offline"
        />
        <p>
          The CampusX notebook loaded a Flipkart MacBook Air M2 listing, then asked the model what
          product the page described. The loader&apos;s job ended when <code>docs[0].page_content</code>{' '}
          held the visible page text. The chain did the answering.
        </p>
        <CodeBlock
          title="Q&A over loaded page text"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-community langchain-openai langchain-core python-dotenv
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()
prompt = PromptTemplate(
    template="Answer the following question \\n {question} from the following text - \\n {text}",
    input_variables=["question", "text"],
)
parser = StrOutputParser()

url = "https://www.flipkart.com/apple-macbook-air-m2-16-gb-256-gb-ssd-macos-sequoia-mc7x4hn-a/p/itmdc5308fa78421"
loader = WebBaseLoader(url)
docs = loader.load()

chain = prompt | model | parser
print(chain.invoke({
    "question": "What is the product that we are talking about?",
    "text": docs[0].page_content,
}))`}
          classification="Standalone — API Required"
        />
        <Callout type="warn">
          JavaScript-rendered SPAs need browser automation—e.g. <code>SeleniumURLLoader</code>—because
          WebBaseLoader only sees the initial HTML response.
        </Callout>
        <p>
          After <code>load()</code>, expect <code>len(docs) == 1</code> for one URL. Metadata usually
          includes <code>source</code> set to that URL. If <code>page_content</code> is mostly
          navigation chrome (&quot;Login&quot;, &quot;Cart&quot;, cookie banners), the site is a poor
          fit for this loader, or you need a more selective HTML parser.
        </p>
      </Section>

      <Section id="csv" title="CSVLoader">
        <p>
          One Document <strong>per row</strong>. <code>page_content</code> holds column/value pairs;
          metadata includes <code>source</code> and <code>row</code> index.
        </p>
        <CodeBlock
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-community

from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="Social_Network_Ads.csv")
docs = loader.load()
print(len(docs))  # e.g. 400
print(docs[0])`}
          classification="Standalone — Offline"
        />
        <p>
          The CampusX CSV has 400 data rows plus a header:{' '}
          <code>User ID, Gender, Age, EstimatedSalary, Purchased</code>. After loading, the first
          Document looks conceptually like this:
        </p>
        <CodeBlock
          title="docs[0] after CSVLoader"
          language="text"
          code={`Document(
    page_content="User ID: 15624510\\nGender: Male\\nAge: 19\\nEstimatedSalary: 19000\\nPurchased: 0",
    metadata={"source": "Social_Network_Ads.csv", "row": 0},
)`}
        />
        <p>
          Why one Document per row? A spreadsheet is already a table of records. Treating each row as
          its own Document lets a later retriever fetch &quot;the 19-year-old male with salary
          19000&quot; without dragging 399 unrelated customers into the prompt.
        </p>
        <Callout type="tip" title="CSV is not a novel">
          Do not concatenate all 400 rows into one string before loading. You would destroy the row
          boundary that CSVLoader already gives you for free.
        </Callout>
      </Section>

      <Section id="dry-run" title="Dry run: follow one file through the loader">
        <p>
          Walk through <code>PyPDFLoader(&quot;dl-curriculum.pdf&quot;).load()</code> as if you were
          the interpreter. Pause after each step and name the object in memory.
        </p>
        <ol>
          <li>
            <strong>Construct.</strong> <code>loader</code> holds the path. No Documents exist yet.
          </li>
          <li>
            <strong>Open.</strong> <code>pypdf</code> reads the PDF catalog and finds 23 pages.
          </li>
          <li>
            <strong>Extract page 0.</strong> Text from the first page becomes{' '}
            <code>page_content</code>. Metadata records source, page index, and total pages.
          </li>
          <li>
            <strong>Repeat</strong> for pages 1 through 22. Each page appends one Document to a list.
          </li>
          <li>
            <strong>Return.</strong> <code>docs</code> is a list of length 23. Nothing has been
            embedded, split, or searched.
          </li>
        </ol>
        <FlowDiagram
          nodes={[
            { label: 'PDF on disk', tone: 'ink' },
            { label: 'Extract page i', tone: 'accent' },
            { label: 'Document i', tone: 'default' },
            { label: 'docs list', tone: 'warm' },
          ]}
          caption="The loader loop: one page in, one Document out, then the next page"
        />
        <p>Print these three checks every time you try a new loader:</p>
        <CodeBlock
          title="Loader health checks"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.

print(type(docs), len(docs))
print(docs[0].metadata)
print(docs[0].page_content[:300])`}
          classification="Continuation"
        />
        <p>
          If <code>len(docs)</code> is surprising, stop. A PDF that returns 1 Document may have been
          loaded with the wrong class. A CSV that returns 1 Document was probably read as plain text.
          A web page whose content is empty was probably rendered by JavaScript.
        </p>
      </Section>

      <Section id="more" title="Ecosystem & custom loaders">
        <p>
          LangChain&apos;s integration catalog covers cloud storage (S3, Azure, Drive), social APIs,
          messaging exports, Notion, GitHub, JSON, YouTube transcripts, and more. When no loader exists,
          subclass <code>BaseLoader</code> and implement <code>load()</code> and{' '}
          <code>lazy_load()</code> for your proprietary API or database.
        </p>
        <p>
          A custom loader still owes the same contract: return Documents with useful{' '}
          <code>page_content</code> and honest <code>metadata</code>. If your company wiki API returns
          JSON, map the article body to <code>page_content</code> and keep <code>article_id</code>,{' '}
          <code>updated_at</code>, and <code>url</code> in metadata.
        </p>
        <Callout type="info">
          Playlist repo:{' '}
          <a
            href="https://github.com/campusx-official/langchain-document-loaders"
            target="_blank"
            rel="noreferrer"
          >
            campusx-official/langchain-document-loaders
          </a>
        </Callout>
      </Section>

      <Section id="misconceptions" title="Misconceptions">
        <ul>
          <li>
            <strong>&quot;A loader searches my files.&quot;</strong> A loader reads sources you already
            named. Search starts at the retriever, after indexing.
          </li>
          <li>
            <strong>&quot;One file always means one Document.&quot;</strong> Text files often do. PDFs
            usually yield one Document per page. CSVs yield one Document per row.
          </li>
          <li>
            <strong>&quot;Metadata is optional decoration.&quot;</strong> Citations, filters, and
            debugging all depend on <code>source</code>, <code>page</code>, and <code>row</code>.
          </li>
          <li>
            <strong>&quot;If page_content printed, the PDF was understood.&quot;</strong> Scanned PDFs
            can return empty strings. Always print a slice of the text.
          </li>
          <li>
            <strong>&quot;WebBaseLoader can read any website.&quot;</strong> It sees the first HTML
            response. Client-rendered apps need a browser loader.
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
                <code>FileNotFoundError</code>
              </td>
              <td>Wrong working directory or filename</td>
              <td>
                Print <code>os.getcwd()</code> and use an absolute path while learning.
              </td>
            </tr>
            <tr>
              <td>
                <code>UnicodeDecodeError</code>
              </td>
              <td>Text file encoding mismatch</td>
              <td>
                Pass <code>encoding=&quot;utf-8&quot;</code> to <code>TextLoader</code>.
              </td>
            </tr>
            <tr>
              <td>PDF Documents are empty</td>
              <td>Scanned pages or image-only PDF</td>
              <td>Switch to an OCR-capable loader such as Unstructured or Textract.</td>
            </tr>
            <tr>
              <td>
                <code>ModuleNotFoundError: pypdf</code>
              </td>
              <td>PDF extra not installed</td>
              <td>
                <code>pip install pypdf</code>
              </td>
            </tr>
            <tr>
              <td>DirectoryLoader returns 0 Documents</td>
              <td>
                <code>glob</code> does not match, or the path is wrong
              </td>
              <td>
                List the folder yourself. Try <code>glob=&quot;**/*.pdf&quot;</code> if files sit in
                subfolders.
              </td>
            </tr>
            <tr>
              <td>Web page text is a login wall</td>
              <td>Site requires cookies or JavaScript</td>
              <td>Use a browser loader, or fetch an official export / API instead of scraping.</td>
            </tr>
            <tr>
              <td>
                Second <code>lazy_load()</code> loop is empty
              </td>
              <td>Generator already consumed</td>
              <td>
                Call <code>lazy_load()</code> again, or use <code>load()</code>.
              </td>
            </tr>
          </tbody>
        </table>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Inspect a text Document">
          Load <code>cricket.txt</code> with UTF-8. Print <code>type(docs)</code>,{' '}
          <code>len(docs)</code>, and <code>docs[0].metadata</code>. Explain why the length is 1.
        </Callout>
        <Callout type="info" title="Solution 1">
          <code>TextLoader(&quot;cricket.txt&quot;, encoding=&quot;utf-8&quot;).load()</code> returns a
          list of one Document. A plain text file has no page structure that this loader splits on, so
          the whole poem lives in <code>docs[0].page_content</code>. Metadata should include{' '}
          <code>source</code>.
        </Callout>

        <Callout type="exercise" title="Exercise 2 — Count PDF pages">
          Load <code>dl-curriculum.pdf</code> with <code>PyPDFLoader</code>. Print{' '}
          <code>len(docs)</code> and <code>docs[1].metadata</code>. What does the page index tell you?
        </Callout>
        <Callout type="info" title="Solution 2">
          You should see one Document per page (23 in the CampusX file).{' '}
          <code>docs[1].metadata[&quot;page&quot;]</code> is typically <code>1</code>, meaning the
          second page, because indexing starts at 0. The metadata is how you later cite a page.
        </Callout>

        <Callout type="exercise" title="Exercise 3 — Folder math">
          Suppose <code>books/</code> contains a 10-page PDF and a 4-page PDF. After{' '}
          <code>DirectoryLoader(..., glob=&quot;*.pdf&quot;, loader_cls=PyPDFLoader).load()</code>,
          what is <code>len(docs)</code>? Why is it not 2?
        </Callout>
        <Callout type="info" title="Solution 3">
          <code>len(docs)</code> is 14. DirectoryLoader applies <code>PyPDFLoader</code> to each
          matching file and concatenates the page Documents. Two files become fourteen page-level
          Documents, each still stamped with its own source path.
        </Callout>

        <Callout type="exercise" title="Exercise 4 — CSV row as a Document">
          Load <code>Social_Network_Ads.csv</code>. Print <code>len(docs)</code> and{' '}
          <code>docs[0].page_content</code>. Why is each row a separate Document?
        </Callout>
        <Callout type="info" title="Solution 4">
          The file has 400 data rows, so <code>len(docs)</code> is 400.{' '}
          <code>page_content</code> lists column names and values for that customer. Separate
          Documents keep one customer retrievable without dragging the whole spreadsheet into the
          prompt.
        </Callout>
      </Section>

      <DocPager path="/document-loaders" />
    </article>
  )
}
