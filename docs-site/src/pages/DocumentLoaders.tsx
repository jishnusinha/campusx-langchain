import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

const toc = [
  { id: 'rag', label: 'RAG context' },
  { id: 'document', label: 'Document objects' },
  { id: 'text', label: 'TextLoader' },
  { id: 'pdf', label: 'PyPDFLoader' },
  { id: 'directory', label: 'DirectoryLoader' },
  { id: 'lazy', label: 'load vs lazy_load' },
  { id: 'web', label: 'WebBaseLoader' },
  { id: 'csv', label: 'CSVLoader' },
  { id: 'more', label: 'More loaders' },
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
          caption="Four core RAG components—the loader is step one"
        />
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
        <Callout type="info">
          You can pipe <code>docs[0].page_content</code> straight into <code>prompt | model | parser</code>{' '}
          to summarize a loaded file—loaders are Runnables-friendly inputs even before you build a full RAG
          stack.
        </Callout>
      </Section>

      <Section id="text" title="TextLoader">
        <p>
          Loads a plain <code>.txt</code> file into a <strong>single</strong> Document—poems, chat logs,
          transcripts, or code snippets. Specify encoding when files are not ASCII.
        </p>
        <CodeBlock
          title="cricket.txt"
          code={`from langchain_community.document_loaders import TextLoader

loader = TextLoader("cricket.txt", encoding="utf-8")
docs = loader.load()

print(type(docs))       # list
print(len(docs))        # 1
print(docs[0].page_content)
print(docs[0].metadata)  # {'source': 'cricket.txt'}`}
        />
      </Section>

      <Section id="pdf" title="PyPDFLoader">
        <p>
          Reads <strong>text-based</strong> PDFs page by page. A 23-page curriculum PDF yields 23
          Documents—one per page—with shared metadata such as <code>page</code>,{' '}
          <code>total_pages</code>, and <code>source</code>.
        </p>
        <CodeBlock
          title="Page-by-page PDF"
          code={`# pip install pypdf
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("dl-curriculum.pdf")
docs = loader.load()

print(len(docs))  # e.g. 23
print(docs[0].page_content[:200])
print(docs[0].metadata)`}
        />
        <Callout type="warn" title="Scanned or complex PDFs">
          PyPDF uses <code>pypdf</code> under the hood—it struggles with scanned images and messy layouts.
          Consider <code>PDFPlumberLoader</code> (tables), <code>UnstructuredPDFLoader</code> / Textract
          (scans), or <code>PyMuPDFLoader</code> when structure matters.
        </Callout>
      </Section>

      <Section id="directory" title="DirectoryLoader">
        <p>
          Batch-load a folder: point at a path, filter with <code>glob</code>, and choose which loader
          class to apply per matching file.
        </p>
        <CodeBlock
          title="Many PDFs in books/"
          code={`from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path="books",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
)
docs = loader.load()
print(len(docs))  # sum of pages across all PDFs`}
        />
        <p>
          Useful <code>glob</code> patterns: <code>**/*.txt</code> (recursive), <code>data/*.csv</code>
          , or <code>**/*</code> for everything (use carefully).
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
          code={`docs = loader.lazy_load()
for document in docs:
    print(document.metadata)`}
        />
      </Section>

      <Section id="web" title="WebBaseLoader">
        <p>
          Fetches static HTML pages (blogs, news, product listings) via <code>requests</code> and strips
          tags with BeautifulSoup. Pass one URL or a list for one Document per page.
        </p>
        <CodeBlock
          title="Single URL"
          code={`from langchain_community.document_loaders import WebBaseLoader

url = "https://example.com/product/macbook-air-m2"
loader = WebBaseLoader(url)
docs = loader.load()

# Chain example: Q&A on page text
# chain = prompt | model | parser
# chain.invoke({"context": docs[0].page_content, "question": "..."})`}
        />
        <Callout type="warn">
          JavaScript-rendered SPAs need browser automation—e.g. <code>SeleniumURLLoader</code>—because
          WebBaseLoader only sees the initial HTML response.
        </Callout>
      </Section>

      <Section id="csv" title="CSVLoader">
        <p>
          One Document <strong>per row</strong>. <code>page_content</code> holds column/value pairs;
          metadata includes <code>source</code> and <code>row</code> index.
        </p>
        <CodeBlock
          code={`from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="Social_Network_Ads.csv")
docs = loader.load()
print(len(docs))  # e.g. 400
print(docs[0])`}
        />
      </Section>

      <Section id="more" title="Ecosystem & custom loaders">
        <p>
          LangChain&apos;s integration catalog covers cloud storage (S3, Azure, Drive), social APIs,
          messaging exports, Notion, GitHub, JSON, YouTube transcripts, and more. When no loader exists,
          subclass <code>BaseLoader</code> and implement <code>load()</code> and{' '}
          <code>lazy_load()</code> for your proprietary API or database.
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

      <DocPager path="/document-loaders" />
    </article>
  )
}