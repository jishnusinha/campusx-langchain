import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram, DiagramFrame } from '../components/Diagram'

export default function Components() {
  return (
    <>
      <DocHero
        kicker="Video 2 · Foundations"
        title="Six core components of LangChain"
        subtitle="Before writing long scripts, it helps to see LangChain as six building blocks. Each block solves one class of problem in LLM applications—from talking to models to remembering chat history to taking real-world actions."
        toc={[
          { id: 'overview', label: 'Roadmap' },
          { id: 'models', label: 'Models' },
          { id: 'prompts', label: 'Prompts' },
          { id: 'chains', label: 'Chains' },
          { id: 'indexes', label: 'Indexes' },
          { id: 'memory', label: 'Memory' },
          { id: 'agents', label: 'Agents' },
        ]}
      />

      <Section id="overview" title="Conceptual roadmap">
        <p>
          LangChain is an open-source framework for LLM-powered apps. It handles{' '}
          <strong>orchestration</strong>, <strong>chains</strong>, and{' '}
          <strong>model-agnostic</strong> development so you can compose pipelines instead of
          hand-wiring every API.
        </p>

        <DiagramFrame caption="The six components at a glance">
          <FlowDiagram
            nodes={[
              { label: 'Models', tone: 'accent' },
              { label: 'Prompts', tone: 'ink' },
              { label: 'Chains', tone: 'warm' },
              { label: 'Indexes', tone: 'default' },
              { label: 'Memory', tone: 'ink' },
              { label: 'Agents', tone: 'accent' },
            ]}
          />
        </DiagramFrame>

        <p>
          The videos that follow dive into each area with code. This page is the map—you can return
          here whenever a tutorial mentions a component and you need the big picture.
        </p>
      </Section>

      <Section id="models" title="1. Models">
        <p>
          In LangChain, <strong>Models</strong> are the standardized interfaces through which your
          application talks to AI models—regardless of whether the weights live on OpenAI’s servers,
          Anthropic’s, or your own GPU.
        </p>

        <h3>The standardization problem</h3>
        <p>
          LLMs solved two classic chatbot challenges: <strong>natural language understanding</strong>{' '}
          and <strong>context-aware text generation</strong>. Because models are huge (often 100+ GB),
          most teams use hosted APIs. The catch: every provider shaped requests and responses
          differently. Switching from OpenAI to Claude used to mean rewriting boilerplate.
        </p>
        <p>
          LangChain’s fix is a common surface: swap <code>ChatOpenAI</code> for{' '}
          <code>ChatAnthropic</code> in roughly two lines and keep <code>.invoke()</code> and{' '}
          <code>result.content</code> the same.
        </p>

        <CodeBlock
          title="Same invoke pattern, different provider"
          code={`from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# model = ChatOpenAI(model="gpt-4o-mini")
model = ChatAnthropic(model="claude-3-5-sonnet-20241022")

result = model.invoke("Explain RAG in one paragraph.")
print(result.content)`}
        />

        <FeatureGrid
          items={[
            {
              title: 'Language models (LLMs / Chat Models)',
              body: 'Text in, text out—for chatbots, generation, summarization, and agents. Prefer Chat Models for new projects; legacy string LLMs are being phased out.',
            },
            {
              title: 'Embedding models',
              body: 'Text in, vector out—for semantic search and RAG. Providers include OpenAI, Mistral, IBM, Ollama, and Hugging Face sentence-transformers.',
            },
          ]}
        />
      </Section>

      <Section id="prompts" title="2. Prompts">
        <p>
          <strong>Prompts</strong> are the instructions and context you send to a model. Outputs are
          highly sensitive to phrasing—&quot;academic tone&quot; versus &quot;fun tone&quot; can
          change the entire response.
        </p>

        <ul>
          <li>
            <strong>Dynamic templates</strong> — Placeholders like <code>{'{topic}'}</code> and{' '}
            <code>{'{emotion}'}</code> via <code>PromptTemplate.from_template()</code>.
          </li>
          <li>
            <strong>Role-based prompts</strong> — <code>ChatPromptTemplate</code> with system and
            human messages to steer persona.
          </li>
          <li>
            <strong>Few-shot prompting</strong> — Show input/output examples so the model learns
            format (e.g., classifying tickets into Billing, Technical, or General).
          </li>
        </ul>

        <CodeBlock
          title="Few-shot style classification (sketch)"
          code={`from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "Classify support tickets into: Billing Issue, Technical Problem, General Inquiry."),
    ("human", "Ticket: {ticket_text}"),
])

chain = template | model
chain.invoke({"ticket_text": "I was charged twice for my subscription."})`}
        />
      </Section>

      <Section id="chains" title="3. Chains">
        <p>
          LangChain is named after <strong>Chains</strong>: pipelines that link components so one
          stage’s output automatically feeds the next—without manual string passing and re-invokes.
        </p>

        <table className="compare-table">
          <thead>
            <tr>
              <th>Chain type</th>
              <th>Behavior</th>
              <th>Example</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Sequential</td>
              <td>Stages run one after another</td>
              <td>Translate 1,000-word English essay → Hindi → summarize under 100 words</td>
            </tr>
            <tr>
              <td>Parallel</td>
              <td>Multiple branches at once, then merge</td>
              <td>Two models research &quot;9/11&quot; in parallel; a third combines reports</td>
            </tr>
            <tr>
              <td>Conditional</td>
              <td>Route on a condition</td>
              <td>Good feedback → thank-you note; bad feedback → email support</td>
            </tr>
          </tbody>
        </table>

        <FlowDiagram
          nodes={[
            { label: 'English text', tone: 'ink' },
            { label: 'LLM: translate', tone: 'accent' },
            { label: 'LLM: summarize', tone: 'warm' },
            { label: 'Hindi summary', tone: 'default' },
          ]}
          caption="Sequential chain: output of step 1 becomes input of step 2"
        />

        <CodeBlock
          title="LCEL sequential chain"
          code={`from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

translate_prompt = ChatPromptTemplate.from_template(
    "Translate the following English text to Hindi:\\n\\n{text}"
)
summarize_prompt = ChatPromptTemplate.from_template(
    "Summarize the following text in under 100 words:\\n\\n{text}"
)

sequential = (
    {"text": lambda x: x["english"]}
    | translate_prompt
    | model
    | StrOutputParser()
    | (lambda hindi: {"text": hindi})
    | summarize_prompt
    | model
    | StrOutputParser()
)`}
        />
      </Section>

      <Section id="indexes" title="4. Indexes">
        <p>
          <strong>Indexes</strong> connect your app to external knowledge—PDFs, websites, company
          databases—so you can answer questions ChatGPT was never trained on (for example your leave
          policy or internal API docs). This is the conceptual home of <strong>RAG</strong>{' '}
          (retrieval-augmented generation).
        </p>

        <FeatureGrid
          items={[
            {
              title: 'Document loader',
              body: 'Pulls raw documents from S3, Google Drive, local folders, or URLs into LangChain Document objects.',
            },
            {
              title: 'Text splitter',
              body: 'Breaks large files into chunks by page, paragraph, or token limit so retrieval stays precise.',
            },
            {
              title: 'Vector store',
              body: 'Persists embedding vectors for fast similarity search (FAISS, Chroma, Pinecone, etc.).',
            },
            {
              title: 'Retriever',
              body: 'Embeds the user query, searches the store, and returns the top-k chunks to pair with the LLM prompt.',
            },
          ]}
        />

        <CodeBlock
          title="Indexes in practice: retriever + prompt"
          code={`from langchain_core.runnables import RunnablePassthrough

rag_prompt = ChatPromptTemplate.from_template(
    "Context:\\n{context}\\n\\nQuestion: {question}"
)

def join_docs(docs):
    return "\\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | join_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | model
    | StrOutputParser()
)`}
        />
      </Section>

      <Section id="memory" title="5. Memory">
        <p>
          LLM API calls are <strong>stateless</strong>. Each request is independent—the model does not
          remember the previous message unless you send history again.
        </p>
        <Callout type="info" title="Classic failure mode">
          You ask &quot;Who is Narendra Modi?&quot; then &quot;How old is he?&quot; A raw single-turn
          call cannot resolve who &quot;he&quot; refers to. Memory components inject prior turns into
          the next invoke.
        </Callout>

        <table className="compare-table">
          <thead>
            <tr>
              <th>Memory type</th>
              <th>What it does</th>
              <th>Trade-off</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>ConversationBufferMemory</td>
              <td>Full transcript on every call</td>
              <td>Simple; token cost grows quickly</td>
            </tr>
            <tr>
              <td>ConversationBufferWindowMemory</td>
              <td>Last N messages only</td>
              <td>Caps cost; may drop old context</td>
            </tr>
            <tr>
              <td>Summarizer-based</td>
              <td>Compress older segments periodically</td>
              <td>Cheaper long chats; summary may lose detail</td>
            </tr>
            <tr>
              <td>Custom memory</td>
              <td>User prefs, facts, structured state</td>
              <td>More engineering; very flexible</td>
            </tr>
          </tbody>
        </table>

        <CodeBlock
          title="Manual message history (concept matches Memory)"
          code={`from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

history = [SystemMessage(content="You are a helpful assistant.")]

def chat(user_text: str) -> str:
    history.append(HumanMessage(content=user_text))
    reply = model.invoke(history)
    history.append(AIMessage(content=reply.content))
    return reply.content

chat("Who is Narendra Modi?")
chat("How old is he?")  # model sees prior Q&A in history`}
        />
      </Section>

      <Section id="agents" title="6. Agents">
        <p>
          Think of agents as <strong>chatbots with superpowers</strong>. A regular chatbot understands
          text and replies. An <strong>AI agent</strong> can reason about a goal and{' '}
          <strong>take actions</strong> using tools—calculators, weather APIs, booking systems.
        </p>

        <FeatureGrid
          items={[
            {
              title: 'Reasoning',
              body: 'Break complex requests into steps (often chain-of-thought style): figure out what data you need before you compute.',
            },
            {
              title: 'Tools',
              body: 'Callable functions or APIs the model can request with structured arguments.',
            },
          ]}
        />

        <p>
          Example query: <em>&quot;Can you multiply today&apos;s temperature in Delhi with 3?&quot;</em>
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Reason: need Delhi temp', tone: 'ink' },
            { label: 'Tool: Weather API', tone: 'accent' },
            { label: '25°C → × 3', tone: 'warm' },
            { label: 'Reply: 75', tone: 'default' },
          ]}
          caption="Agent loop: plan → tool call → answer"
        />

        <CodeBlock
          title="Tool definitions (modern LangChain shape)"
          code={`from langchain_core.tools import tool

@tool
def get_temperature(city: str) -> float:
    """Return current temperature in Celsius for a city."""
    # Call a real weather API in production
    return 25.0 if city.lower() == "delhi" else 20.0

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

# Agents bind tools to a model and loop until the model produces a final answer.`}
        />

        <Callout type="tip" title="Where to go next">
          The <strong>Models</strong> and <strong>Prompts</strong> pages next in this curriculum walk
          through provider setup and template patterns with full code demos from the CampusX playlist.
        </Callout>
      </Section>

      <DocPager path="/components" />
    </>
  )
}