import { DocHero, Section, FeatureGrid, DocPager } from '../components/DocPrimitives'
import { Callout } from '../components/Callout'
import { CodeBlock } from '../components/CodeBlock'
import { FlowDiagram } from '../components/Diagram'

export default function Models() {
  return (
    <>
      <DocHero
        kicker="Video 3 · Core Building Blocks"
        title="Models in LangChain"
        subtitle="The Models component is LangChain’s common front door to language and embedding APIs. Learn when to use Chat Models versus legacy LLMs, how to swap providers without rewriting your app, and how embeddings power semantic search."
        toc={[
          { id: 'models-component', label: 'What is the Models component?' },
          { id: 'llm-vs-chat', label: 'LLMs vs Chat Models' },
          { id: 'setup', label: 'Project setup' },
          { id: 'chat-demos', label: 'Chat model demos' },
          { id: 'parameters', label: 'temperature & tokens' },
          { id: 'open-source', label: 'Open vs closed source' },
          { id: 'huggingface', label: 'Hugging Face' },
          { id: 'embeddings', label: 'Embedding models' },
          { id: 'similarity', label: 'Document similarity' },
        ]}
      />

      <Section id="models-component" title="What is the Models component?">
        <p>
          A <strong>standardized interface</strong> lets your application interact with different AI
          providers without rewriting integration code each time you change vendors.
        </p>
        <FeatureGrid
          items={[
            {
              title: 'Language models',
              body: 'Text in → text out. Chatbots, summarization, translation, code generation, and agent reasoning.',
            },
            {
              title: 'Embedding models',
              body: 'Text in → vector (list of numbers) out. Semantic search, clustering, and RAG retrieval.',
            },
          ]}
        />
      </Section>

      <Section id="llm-vs-chat" title="Language models: LLMs vs Chat Models">
        <p>
          LangChain splits language models into legacy <strong>LLMs</strong> (single string in, string
          out) and recommended <strong>Chat Models</strong> (sequences of messages in, chat message
          object out). New projects should use Chat Models; LangChain is gradually deprecating legacy
          LLMs for greenfield work.
        </p>

        <table className="compare-table">
          <thead>
            <tr>
              <th>Feature</th>
              <th>LLMs (legacy)</th>
              <th>Chat Models (recommended)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Purpose</td>
              <td>Free-form generation, QA, translation</td>
              <td>Multi-turn chat, assistants, tutors</td>
            </tr>
            <tr>
              <td>Input / output</td>
              <td>Plain string → plain string</td>
              <td>Messages → message object (use <code>.content</code>)</td>
            </tr>
            <tr>
              <td>Training emphasis</td>
              <td>Broad web text</td>
              <td>Pre-trained + fine-tuned on conversations</td>
            </tr>
            <tr>
              <td>Conversation memory</td>
              <td>None built-in</td>
              <td>Designed for multi-turn history</td>
            </tr>
            <tr>
              <td>Role awareness</td>
              <td>None</td>
              <td>System / user / assistant roles</td>
            </tr>
            <tr>
              <td>Base class</td>
              <td><code>BaseLLM</code></td>
              <td><code>BaseChatModel</code></td>
            </tr>
          </tbody>
        </table>

        <CodeBlock
          title="Legacy LLM vs Chat Model (OpenAI)"
          code={`from dotenv import load_dotenv
from langchain_openai import OpenAI, ChatOpenAI

load_dotenv()

# Legacy: string in → string out
llm = OpenAI(model="gpt-3.5-turbo-instruct")
print(llm.invoke("What is the capital of India?"))

# Recommended: message object out
chat = ChatOpenAI(model="gpt-4o-mini")
result = chat.invoke("What is the capital of India?")
print(result.content)`}
        />
      </Section>

      <Section id="setup" title="Project setup">
        <p>
          Create a virtual environment, install LangChain provider packages, and load API keys from a{' '}
          <code>.env</code> file—never commit secrets to git.
        </p>
        <CodeBlock
          title="Environment and dependencies"
          code={`# requirements.txt (typical for this video series)
# langchain langchain-openai langchain-anthropic langchain-google-genai
# langchain-huggingface python-dotenv scikit-learn

python -m venv venv
# Windows: venv\\Scripts\\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# .env
# OPENAI_API_KEY=...
# ANTHROPIC_API_KEY=...
# GOOGLE_API_KEY=...
# HUGGINGFACEHUB_API_TOKEN=...`}
        />
      </Section>

      <Section id="chat-demos" title="Chat model demos across providers">
        <p>
          The CampusX demos use the same <code>.invoke()</code> and <code>result.content</code>{' '}
          pattern whether the backend is OpenAI, Anthropic, or Google.
        </p>

        <CodeBlock
          title="OpenAI ChatOpenAI"
          code={`from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(
    model="gpt-4o",
    temperature=0.7,
    max_completion_tokens=256,
)
result = model.invoke("Write a 5-line poem on cricket.")
print(result.content)`}
        />

        <CodeBlock
          title="Anthropic ChatAnthropic"
          code={`from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()
model = ChatAnthropic(model="claude-3-5-sonnet-20241022")
result = model.invoke("What is the capital of India?")
print(result.content)`}
        />

        <CodeBlock
          title="Google ChatGoogleGenerativeAI"
          code={`from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-1.5-pro")
result = model.invoke("What is the capital of India?")
print(result.content)`}
        />
      </Section>

      <Section id="parameters" title="Important parameters: temperature and tokens">
        <Callout type="info" title="Temperature clarified (Video 4 correction)">
          Temperature controls <strong>repeatability and randomness</strong> for the same prompt—not
          just “0 = boring, 2 = creative.” At <code>temperature=0</code>, repeated runs are nearly
          identical; at <code>1.5</code>, outputs vary noticeably even with the same input.
        </Callout>

        <table className="compare-table">
          <thead>
            <tr>
              <th>temperature</th>
              <th>Typical use</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>0.0 – 0.3</td>
              <td>Math, code, extraction—factual and deterministic</td>
            </tr>
            <tr>
              <td>0.5 – 0.7</td>
              <td>General Q&A and explanations</td>
            </tr>
            <tr>
              <td>0.9 – 1.2</td>
              <td>Creative writing, storytelling</td>
            </tr>
            <tr>
              <td>1.5+</td>
              <td>Maximum variation and brainstorming</td>
            </tr>
          </tbody>
        </table>
        <p>
          <code>max_completion_tokens</code> caps how much the model generates—important because API
          pricing is usually per million tokens.
        </p>
      </Section>

      <Section id="open-source" title="Closed-source vs open-source">
        <table className="compare-table">
          <thead>
            <tr>
              <th>Aspect</th>
              <th>Open-source</th>
              <th>Closed-source (API)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Cost</td>
              <td>Free to download; you pay for hardware</td>
              <td>Pay per API usage</td>
            </tr>
            <tr>
              <td>Control</td>
              <td>Fine-tune, modify, deploy anywhere</td>
              <td>Provider runs infrastructure</td>
            </tr>
            <tr>
              <td>Data privacy</td>
              <td>Data can stay on your machines</td>
              <td>Data sent to third-party servers</td>
            </tr>
            <tr>
              <td>Customization</td>
              <td>Strong for domain fine-tuning</td>
              <td>Limited</td>
            </tr>
          </tbody>
        </table>
        <p>
          Open-source trade-offs: you need capable GPUs for large models, setup is more involved, and
          top-tier proprietary models often lead on general reasoning and multimodal features. Hugging
          Face hosts popular families: Llama, Mistral, Falcon, DeepSeek, Qwen, BLOOM, and more.
        </p>
      </Section>

      <Section id="huggingface" title="Running Hugging Face models in LangChain">
        <FlowDiagram
          nodes={[
            { label: 'Inference API', tone: 'accent' },
            { label: 'or', tone: 'default' },
            { label: 'Local pipeline', tone: 'warm' },
            { label: 'ChatHuggingFace', tone: 'ink' },
          ]}
          caption="Two paths: hosted HF Endpoint vs downloaded weights"
        />

        <CodeBlock
          title="Hugging Face Inference API"
          code={`from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India?").content)`}
        />

        <CodeBlock
          title="Hugging Face local download"
          code={`import os
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

os.environ["HF_HOME"] = "D:/huggingface_cache"  # optional cache path

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 100},
)
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India?").content)`}
        />
      </Section>

      <Section id="embeddings" title="Embedding models">
        <p>
          Embeddings turn text into dense vectors so you can measure semantic similarity. LangChain
          exposes the same methods across providers: <code>embed_query()</code> for one string and{' '}
          <code>embed_documents()</code> for batches.
        </p>

        <CodeBlock
          title="OpenAI embeddings (with optional dimensions)"
          code={`from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()
embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

query_vec = embedding.embed_query("Delhi is the capital of India")
doc_vecs = embedding.embed_documents([
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
])`}
        />

        <CodeBlock
          title="Hugging Face embeddings (local, 384-dim MiniLM)"
          code={`from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector = embedding.embed_documents(["Delhi is the capital of India"])
print(len(vector[0]), "dimensions")`}
        />

        <Callout type="tip" title="Why vector databases come next">
          Re-embedding your whole corpus on every script run is wasteful. In production you embed
          documents once, persist vectors in a <strong>vector database</strong>, and only embed new
          queries at search time.
        </Callout>
      </Section>

      <Section id="similarity" title="Mini-project: document similarity search">
        <p>
          The playlist demo embeds short cricket-player bios, compares the query embedding to every
          document embedding with cosine similarity, and returns the best match— the same math RAG
          retrievers use before a vector DB indexes at scale.
        </p>

        <CodeBlock
          title="document_similarity.py (from the series)"
          code={`from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

documents = [
    "Virat Kohli is an Indian cricketer known for aggressive batting.",
    "MS Dhoni is a former Indian captain famous for calm finishing.",
    "Sachin Tendulkar holds many batting records.",
    "Rohit Sharma is known for elegant batting and double centuries.",
    "Jasprit Bumrah is a world-class fast bowler.",
]

query = "Who is known for aggressive batting?"
doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)[0]
best_idx = scores.argmax()
print("Best match:", documents[best_idx])`}
        />
      </Section>

      <DocPager path="/models" />
    </>
  )
}