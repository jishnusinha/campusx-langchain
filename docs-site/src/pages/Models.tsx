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
          { id: 'story', label: 'The engineering problem' },
          { id: 'models-component', label: 'What is the Models component?' },
          { id: 'llm-vs-chat', label: 'LLMs vs Chat Models' },
          { id: 'setup', label: 'Project setup' },
          { id: 'chat-demos', label: 'Chat model demos' },
          { id: 'parameters', label: 'temperature & tokens' },
          { id: 'open-source', label: 'Open vs closed source' },
          { id: 'huggingface', label: 'Hugging Face' },
          { id: 'embeddings', label: 'Embedding models' },
          { id: 'similarity', label: 'Document similarity' },
          { id: 'misconceptions', label: 'Misconceptions' },
          { id: 'troubleshooting', label: 'Troubleshooting' },
          { id: 'exercises', label: 'Exercises' },
        ]}
      />

      <Section id="story" title="Three vendors, one product deadline">
        <p>
          You are building the first version of a campus helpdesk bot. Finance approved OpenAI this
          week. Next month procurement may force Anthropic. A research teammate wants to try a local
          Llama variant for privacy. Meanwhile search over lecture notes needs embeddings, which are
          a different kind of model entirely.
        </p>
        <p>
          The naive approach is to write raw HTTP calls against each vendor&apos;s SDK, parse each
          JSON shape by hand, and sprinkle <code>if provider == ...</code> through the codebase.
        </p>
        <h3>Why the naive approach fails</h3>
        <ul>
          <li>
            OpenAI returns <code>choices[0].message.content</code>. Another SDK returns a different
            nest of keys. Every swap becomes a scavenger hunt.
          </li>
          <li>
            Chat models expect a list of role messages. Legacy completion models expect one string.
            Mixing them produces confusing bugs.
          </li>
          <li>
            Temperature, max tokens, and model names are spelled differently across providers, so
            experiments are not comparable.
          </li>
          <li>
            Embedding calls get copy-pasted beside chat calls, and someone later embeds queries with
            a different model than the documents.
          </li>
        </ul>
        <Callout type="concept" title="Intuition before jargon">
          A language model is a text-in, text-out engine. An embedding model is a text-in,
          numbers-out engine. LangChain&apos;s Models component is the power adapter: different wall
          sockets, one plug shape for your application—<code>invoke</code> for chat,{' '}
          <code>embed_query</code> / <code>embed_documents</code> for vectors.
        </Callout>
      </Section>

      <Section id="models-component" title="What is the Models component?">
        <p>
          A <strong>standardized interface</strong> lets your application interact with different AI
          providers without rewriting integration code each time you change vendors.
        </p>
        <p>
          In practice you construct a Python object such as <code>ChatOpenAI</code> or{' '}
          <code>OpenAIEmbeddings</code>, then call methods that LangChain implements for every
          supported backend. Your routes, chains, and tests stay stable.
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
        <p>
          <strong>Intuition:</strong> early GPT-3 style APIs were &quot;complete this string.&quot;
          Modern assistants are &quot;here is a conversation with roles: system, user, assistant.&quot;
          Chat Models match how today&apos;s APIs actually work. A string is still accepted as a
          shortcut for a single human message.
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
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
from langchain_openai import OpenAI, ChatOpenAI

# load_dotenv() reads .env into process environment variables.
# OPENAI_API_KEY must be set there. Do not hard-code a real key.
load_dotenv()

# Legacy: string in → string out
# OpenAI() here is the completion-style LLM wrapper, not ChatOpenAI.
llm = OpenAI(model="gpt-3.5-turbo-instruct")
print(llm.invoke("What is the capital of India?"))
# Conceptual output (plain str):
# "New Delhi"

# Recommended: message object out
chat = ChatOpenAI(model="gpt-4o-mini")
result = chat.invoke("What is the capital of India?")
# result is an AIMessage. Conceptual fields:
#   result.content = "The capital of India is New Delhi."
#   result.type    = "ai"
print(result.content)`}
          classification="Standalone — API Required"
        />

        <h3>Dry run: same question, two return types</h3>
        <ol>
          <li>
            <code>llm.invoke(...)</code> returns a Python <code>str</code>. You can{' '}
            <code>print</code> it directly.
          </li>
          <li>
            <code>chat.invoke(...)</code> returns an <code>AIMessage</code>. Printing{' '}
            <code>result</code> shows a debug representation. Printing <code>result.content</code>{' '}
            shows the answer text.
          </li>
          <li>
            If a later chain expects a string and you pass the chat model without a parser, you will
            see object-shaped bugs. That is why later videos introduce <code>StrOutputParser</code>.
          </li>
        </ol>
        <Callout type="warn" title="Common mistake">
          Beginners copy <code>print(result)</code> from a legacy LLM tutorial into Chat Model code
          and think the model failed because the output looks like an object. The call succeeded.
          Read <code>.content</code>.
        </Callout>
      </Section>

      <Section id="setup" title="Project setup">
        <p>
          Create a virtual environment, install LangChain provider packages, and load API keys from a{' '}
          <code>.env</code> file—never commit secrets to git.
        </p>
        <p>
          A virtual environment is an isolated Python install for this project so package versions do
          not collide with other work. <code>python-dotenv</code> loads key=value pairs from{' '}
          <code>.env</code> into <code>os.environ</code> so provider classes can find them.
        </p>
        <CodeBlock
          title="Environment and dependencies"
          language="bash"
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
        <Callout type="warn" title="Secrets">
          The <code>.env</code> lines above are placeholders. Put real keys only in your local{' '}
          <code>.env</code>, add <code>.env</code> to <code>.gitignore</code>, and prefer environment
          variables over constructor arguments like <code>api_key=&quot;sk-...&quot;</code>.
        </Callout>
        <h3>What each setup command does</h3>
        <ul>
          <li>
            <code>python -m venv venv</code> creates a folder named <code>venv</code> with its own
            interpreter and <code>pip</code>.
          </li>
          <li>
            Activation changes your shell so <code>python</code> and <code>pip</code> point at that
            folder.
          </li>
          <li>
            <code>pip install -r requirements.txt</code> installs LangChain core plus the provider
            packages you actually import.
          </li>
          <li>
            <code>load_dotenv()</code> in Python is what makes the <code>.env</code> file visible to
            <code>ChatOpenAI</code> and friends.
          </li>
        </ul>
      </Section>

      <Section id="chat-demos" title="Chat model demos across providers">
        <p>
          The CampusX demos use the same <code>.invoke()</code> and <code>result.content</code>{' '}
          pattern whether the backend is OpenAI, Anthropic, or Google.
        </p>
        <p>
          Model names are provider-specific product ids. <code>gpt-4o</code> and{' '}
          <code>gpt-4o-mini</code> are OpenAI chat models; mini is cheaper and usually enough for
          learning. <code>claude-3-5-sonnet-20241022</code> pins an Anthropic snapshot.{' '}
          <code>gemini-1.5-pro</code> selects a Google Gemini model. If a name is retired, the API
          returns a not-found error—update the string, not the rest of your app.
        </p>

        <CodeBlock
          title="OpenAI ChatOpenAI"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
model = ChatOpenAI(
    model="gpt-4o",                 # which OpenAI chat model to call
    temperature=0.7,                # randomness; explained in the next section
    max_completion_tokens=256,      # hard cap on generated tokens
)
result = model.invoke("Write a 5-line poem on cricket.")
print(result.content)
# Conceptual output: five short lines about cricket.
# If the poem would exceed 256 completion tokens, generation stops at the cap.`}
          classification="Standalone — API Required"
        />

        <CodeBlock
          title="Anthropic ChatAnthropic"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-anthropic
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()  # expects ANTHROPIC_API_KEY in the environment
model = ChatAnthropic(model="claude-3-5-sonnet-20241022")
result = model.invoke("What is the capital of India?")
print(result.content)
# Same application-level shape as ChatOpenAI:
#   result is an AIMessage
#   result.content is a string, conceptually "New Delhi" or a full sentence`}
          classification="Standalone — API Required"
        />

        <CodeBlock
          title="Google ChatGoogleGenerativeAI"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-google-genai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()  # expects GOOGLE_API_KEY in the environment
model = ChatGoogleGenerativeAI(model="gemini-1.5-pro")
result = model.invoke("What is the capital of India?")
print(result.content)`}
          classification="Standalone — API Required"
        />

        <h3>Dry run: swapping providers without rewriting the app</h3>
        <ol>
          <li>Install the matching package and set that provider&apos;s environment variable.</li>
          <li>
            Change the constructor from <code>ChatOpenAI</code> to <code>ChatAnthropic</code> or{' '}
            <code>ChatGoogleGenerativeAI</code>, and change the <code>model=</code> string.
          </li>
          <li>
            Leave <code>model.invoke(...)</code> and <code>result.content</code> unchanged. That is
            the standardization payoff.
          </li>
        </ol>
      </Section>

      <Section id="parameters" title="Important parameters: temperature and tokens">
        <p>
          Two knobs dominate first experiments: <strong>temperature</strong> and a{' '}
          <strong>generation length cap</strong>. Model name chooses the brain. These knobs choose
          how that brain samples tokens and when it must stop.
        </p>
        <Callout type="info" title="Temperature clarified (Video 4 correction)">
          Temperature controls <strong>repeatability and randomness</strong> for the same prompt—not
          just “0 = boring, 2 = creative.” At <code>temperature=0</code>, repeated runs are nearly
          identical; at <code>1.5</code>, outputs vary noticeably even with the same input.
        </Callout>

        <p>
          Under the hood, a language model assigns a probability to each possible next token.
          Temperature reshapes that distribution before sampling. Low temperature concentrates mass
          on the most likely tokens, so the same prompt tends to produce the same answer. High
          temperature flattens the distribution, so less likely tokens get a chance—useful for
          brainstorming, risky for extraction and math.
        </p>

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
        <p>
          Tokens are subword pieces, not exactly words. &quot;cricket&quot; might be one token;
          a long technical term might be several. The cap applies to <em>output</em> tokens in this
          OpenAI chat parameter. Input tokens still count toward cost and toward the model&apos;s
          context window. Older snippets used <code>max_tokens</code>; current OpenAI chat models
          prefer <code>max_completion_tokens</code>. Hugging Face pipelines often use{' '}
          <code>max_new_tokens</code> for the same idea.
        </p>

        <CodeBlock
          title="Dry run: same poem prompt, two temperatures"
          code={`# Same model, same prompt, different temperature.
# prompt = "Write a 5-line poem on cricket."

# Run A: temperature=0
#   attempt 1 and attempt 2 are nearly identical.
#   Good if you need a stable demo or a graded extraction.

# Run B: temperature=1.2
#   attempt 1 and attempt 2 can use different imagery and rhyme.
#   Good for creative variation; bad if a downstream parser expects
#   a fixed JSON schema.

# max_completion_tokens=16 with a poem prompt:
#   the model may stop mid-line because it hit the cap.
#   Raise the cap or shorten the requested output.`}
          language="text"
          classification="Illustrative Excerpt"
        />
      </Section>

      <Section id="open-source" title="Closed-source vs open-source">
        <p>
          Closed-source here means you call a hosted API and never receive the weights. Open-source
          (more precisely, open-weight) means you can download the model files and run them on your
          hardware or a rented GPU.
        </p>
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
        <p>
          For this course, start with hosted APIs so you can learn LangChain without debugging CUDA.
          Move local when privacy, offline use, or cost at huge volume justifies the ops work.
        </p>
      </Section>

      <Section id="huggingface" title="Running Hugging Face models in LangChain">
        <p>
          Hugging Face is a hub of model repositories plus libraries to download or remotely call
          those models. LangChain wraps two common paths: a hosted Inference Endpoint, or a local
          Transformers pipeline.
        </p>
        <FlowDiagram
          nodes={[
            { label: 'Inference API', tone: 'accent' },
            { label: 'or', tone: 'default' },
            { label: 'Local pipeline', tone: 'warm' },
            { label: 'ChatHuggingFace', tone: 'ink' },
          ]}
          caption="Two paths: hosted HF Endpoint vs downloaded weights"
        />

        <h3>Read the Hugging Face diagram</h3>
        <ol>
          <li>
            <strong>Inference API</strong> — weights stay on Hugging Face servers. You send text and
            receive generations, similar to OpenAI, using <code>HUGGINGFACEHUB_API_TOKEN</code>.
          </li>
          <li>
            <strong>or Local pipeline</strong> — you download <code>TinyLlama/...</code> into a cache
            and run generation on your machine. First run is slow because of the download.
          </li>
          <li>
            <strong>ChatHuggingFace</strong> — both paths can be wrapped so your code still calls{' '}
            <code>model.invoke(...).content</code>. The chat wrapper adapts a text-generation
            backend to the chat-model interface.
          </li>
        </ol>

        <CodeBlock
          title="Hugging Face Inference API"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install python-dotenv langchain-huggingface

from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
# HuggingFaceEndpoint calls a hosted repo. task= must match the model card.
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
)
# ChatHuggingFace adapts that endpoint to the chat invoke/content pattern.
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India?").content)`}
          classification="Standalone — Offline"
        />

        <CodeBlock
          title="Hugging Face local download"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-huggingface

import os
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

os.environ["HF_HOME"] = "D:/huggingface_cache"  # optional cache path

# from_model_id downloads (once) and builds a local generation pipeline.
# pipeline_kwargs are forwarded to Transformers generation:
#   temperature=0.5     → moderate randomness
#   max_new_tokens=100  → stop after 100 newly generated tokens
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 100},
)
model = ChatHuggingFace(llm=llm)
print(model.invoke("What is the capital of India?").content)`}
          classification="Standalone — Offline"
        />

        <h3>Dry run: first local invoke</h3>
        <ol>
          <li>
            <code>from_model_id</code> checks <code>HF_HOME</code>. If the weights are absent, it
            downloads them. This can take minutes.
          </li>
          <li>
            The pipeline loads the model into RAM or GPU memory.
          </li>
          <li>
            <code>ChatHuggingFace.invoke</code> formats the user string as a chat turn, generates at
            most 100 new tokens, and returns an <code>AIMessage</code>.
          </li>
          <li>
            TinyLlama is small on purpose for laptops. Do not expect GPT-4-class reasoning from a
            1.1B model.
          </li>
        </ol>
      </Section>

      <Section id="embeddings" title="Embedding models">
        <p>
          Embeddings turn text into dense vectors so you can measure semantic similarity. LangChain
          exposes the same methods across providers: <code>embed_query()</code> for one string and{' '}
          <code>embed_documents()</code> for batches.
        </p>
        <p>
          <strong>Intuition:</strong> each sentence becomes a point in a high-dimensional space.
          Nearby points are similar in meaning. You never show these numbers to the end user; you
          use them to rank documents.
        </p>

        <CodeBlock
          title="OpenAI embeddings (with optional dimensions)"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-openai
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()
# dimensions=300 asks the API to return shorter vectors than the default.
# Shorter vectors are cheaper to store; they can lose a little ranking quality.
embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

query_vec = embedding.embed_query("Delhi is the capital of India")
# Conceptual: query_vec is a list of 300 floats, e.g. [0.012, -0.044, ...]
# len(query_vec) == 300

doc_vecs = embedding.embed_documents([
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
])
# Conceptual:
#   len(doc_vecs) == 3          # one vector per input string
#   len(doc_vecs[0]) == 300     # same width as the query vector
#   doc_vecs[0] should be closest to query_vec`}
          classification="Standalone — API Required"
        />

        <CodeBlock
          title="Hugging Face embeddings (local, 384-dim MiniLM)"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-huggingface

from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector = embedding.embed_documents(["Delhi is the capital of India"])
print(len(vector[0]), "dimensions")
# Expected print: 384 dimensions
# vector is a list of one vector because embed_documents always returns a batch.
# vector[0] is the 384 floats for that single sentence.`}
          classification="Standalone — Offline"
        />

        <h3>What embed_documents returns, conceptually</h3>
        <p>
          If you pass <em>n</em> strings, you get a list of <em>n</em> vectors. Each vector is a list
          of floats whose length is the model&apos;s dimensionality: 300 in the OpenAI example
          because we requested it, 384 for MiniLM, often 1536 or 3072 for default OpenAI embedding
          models. Order matches the input list. Nothing in the return value is a human-readable
          label like &quot;capital city&quot;; meaning is encoded only in the geometry.
        </p>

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
        <p>
          Cosine similarity measures the angle between two vectors. scikit-learn&apos;s{' '}
          <code>cosine_similarity</code> expects 2D arrays, which is why the query is wrapped as{' '}
          <code>[query_embedding]</code>. The result is a matrix; <code>[0]</code> takes the first
          row of scores, one score per document.
        </p>

        <CodeBlock
          title="document_similarity.py (from the series)"
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install python-dotenv langchain-openai sklearn
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from dotenv import load_dotenv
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
          classification="Standalone — API Required"
        />

        <CodeBlock
          title="Conceptual intermediate values for the similarity demo"
          code={`# After embedding (shapes only; floats omitted):
#   doc_embeddings → 5 vectors, each of length 300
#   query_embedding → 1 vector of length 300
#
# scores might look like:
#   [0.84, 0.41, 0.52, 0.63, 0.22]
#    Virat Dhoni Sachin Rohit Bumrah
#
# scores.argmax() → 0
# documents[0] → "Virat Kohli is an Indian cricketer known for aggressive batting."
#
# The query never said "Kohli". Similarity still ranks the aggressive-batting
# bio first because the embedding space placed those meanings nearby.`}
          language="text"
          classification="Illustrative Excerpt"
        />

        <h3>Dry run: line by line</h3>
        <ol>
          <li>Five bios go into <code>embed_documents</code> → five vectors.</li>
          <li>The question goes into <code>embed_query</code> → one vector of the same width.</li>
          <li>
            <code>cosine_similarity</code> compares the query to all five bios in one call.
          </li>
          <li>
            <code>argmax()</code> returns the index of the highest score, not the score itself.
          </li>
          <li>
            Indexing <code>documents[best_idx]</code> recovers the original text to show the user
            or to send onward to an LLM.
          </li>
        </ol>
      </Section>

      <Section id="misconceptions" title="Misconceptions about models">
        <ul>
          <li>
            <strong>&quot;ChatOpenAI is ChatGPT the product.&quot;</strong> It is an API client for
            OpenAI chat models. Product features like browsing are not automatically included.
          </li>
          <li>
            <strong>&quot;temperature=0 makes the model truthful.&quot;</strong> It makes sampling
            more deterministic. A deterministic wrong answer is still wrong.
          </li>
          <li>
            <strong>&quot;A bigger max token cap improves quality.&quot;</strong> It only allows
            longer outputs. Quality comes from the model, prompt, and context.
          </li>
          <li>
            <strong>&quot;Embeddings are summaries.&quot;</strong> You cannot decode a vector back
            into the original paragraph with a simple print. Keep the original text beside the
            vector.
          </li>
          <li>
            <strong>&quot;Local TinyLlama should match GPT-4o.&quot;</strong> Parameter count,
            training data, and hardware differ. Use small local models to learn the plumbing.
          </li>
        </ul>
      </Section>

      <Section id="troubleshooting" title="Troubleshooting model calls">
        <ul>
          <li>
            <strong>401 / authentication error.</strong> The environment variable is missing,
            misspelled, or <code>load_dotenv()</code> did not run. Confirm the variable name for
            that provider.
          </li>
          <li>
            <strong>404 model not found.</strong> The <code>model=</code> or <code>repo_id=</code>{' '}
            string is outdated or not enabled for your account.
          </li>
          <li>
            <strong>Printed output looks like AIMessage(...).</strong> You printed the chat result
            object. Use <code>.content</code>.
          </li>
          <li>
            <strong>Poem cuts off.</strong> <code>max_completion_tokens</code> or{' '}
            <code>max_new_tokens</code> is too small.
          </li>
          <li>
            <strong>Hugging Face local run is extremely slow or crashes.</strong> The machine may
            lack RAM/GPU. Use the Inference API path or a smaller model while learning.
          </li>
          <li>
            <strong>Similarity scores look random.</strong> Query and documents were embedded with
            different models or different <code>dimensions</code>, or you compared vectors of
            unequal length.
          </li>
          <li>
            <strong>ImportError: langchain_huggingface.</strong> Provider packages are separate.
            Install the package that matches the import.
          </li>
        </ul>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Choose the model family">
          You must (a) answer a student in chat and (b) rank lecture-note chunks for that question.
          Which LangChain model family does each job, and which methods do you call?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> (a) Use a Chat Model such as{' '}
          <code>ChatOpenAI</code> and call <code>invoke</code>, then read <code>.content</code>. (b)
          Use an embedding model such as <code>OpenAIEmbeddings</code>: <code>embed_documents</code>{' '}
          for the chunks (once, at index time) and <code>embed_query</code> for the student
          question. A chat model does not replace embeddings for ranking.
        </p>

        <Callout type="exercise" title="Exercise 2 — Temperature and tokens">
          A JSON extraction endpoint sometimes returns extra commentary, and sometimes truncates
          mid-object. Which parameter would you lower first, and which would you raise, and why?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> Lower <code>temperature</code> toward 0 so the
          model sticks to the most likely, schema-following tokens instead of adding commentary.
          Raise <code>max_completion_tokens</code> if the JSON is being cut off by the generation
          cap. Temperature does not fix truncation; the token cap does not fix rambling.
        </p>

        <Callout type="exercise" title="Exercise 3 — Read embed_documents">
          <code>embed_documents</code> is called on the five cricket bios with{' '}
          <code>dimensions=300</code>. What is <code>len(doc_embeddings)</code>, what is{' '}
          <code>len(doc_embeddings[0])</code>, and why must <code>query_embedding</code> have that
          same inner length?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> <code>len(doc_embeddings)</code> is 5, one vector
          per bio. <code>len(doc_embeddings[0])</code> is 300 because of the <code>dimensions</code>{' '}
          argument. Cosine similarity compares coordinates position by position, so the query vector
          must also be length 300 from the same embedding model.
        </p>
      </Section>

      <DocPager path="/models" />
    </>
  )
}
