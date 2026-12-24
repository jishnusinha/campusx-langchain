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
          { id: 'story', label: 'The engineering problem' },
          { id: 'overview', label: 'Roadmap' },
          { id: 'models', label: 'Models' },
          { id: 'prompts', label: 'Prompts' },
          { id: 'chains', label: 'Chains' },
          { id: 'indexes', label: 'Indexes' },
          { id: 'memory', label: 'Memory' },
          { id: 'agents', label: 'Agents' },
          { id: 'misconceptions', label: 'Misconceptions' },
          { id: 'troubleshooting', label: 'Troubleshooting' },
          { id: 'exercises', label: 'Exercises' },
        ]}
      />

      <Section id="story" title="A support bot that grew six problems">
        <p>
          Your team ships an internal assistant for a SaaS company. Week 1 is easy: call a chat API
          with the user&apos;s sentence and print the reply. Week 2, legal wants a fixed tone and a
          rule: never invent refund policy. Week 3, answers must come from the company wiki, not from
          the public internet. Week 4, users say &quot;do that again for last month.&quot; Week 5,
          finance asks the bot to multiply yesterday&apos;s ticket volume by the average refund.
        </p>
        <p>
          Each new request is a different class of problem. If you keep stuffing everything into one
          giant <code>if/else</code> script, you will rewrite the same glue every time a vendor,
          prompt, or data source changes. LangChain&apos;s six components are a map of those problem
          classes.
        </p>
        <h3>Why the naive one-script approach fails</h3>
        <ul>
          <li>
            The model call is hard-wired to one provider&apos;s SDK, so a pricing change forces a
            rewrite.
          </li>
          <li>
            Prompts are f-strings scattered across handlers, so tone and safety rules drift.
          </li>
          <li>
            Wiki search is a separate script whose output is pasted by hand into the next call.
          </li>
          <li>
            Follow-up questions fail because each HTTP request is stateless.
          </li>
          <li>
            The model cannot see yesterday&apos;s ticket volume unless you give it a tool—and a loop
            that lets it use that tool.
          </li>
        </ul>
        <Callout type="concept" title="Intuition before jargon">
          Models are the brain you rent. Prompts are the briefing you hand that brain. Chains are
          the assembly line. Indexes are the filing cabinet of company knowledge. Memory is the
          notebook of what was already said. Agents are the intern who can pick up the phone and
          call another system before answering.
        </Callout>
      </Section>

      <Section id="overview" title="Conceptual roadmap">
        <p>
          LangChain is an open-source framework for LLM-powered apps. It handles{' '}
          <strong>orchestration</strong>, <strong>chains</strong>, and{' '}
          <strong>model-agnostic</strong> development so you can compose pipelines instead of
          hand-wiring every API.
        </p>
        <p>
          Orchestration means coordinating several steps. Model-agnostic means your application code
          talks to a LangChain interface, not to one vendor&apos;s JSON schema. You can still choose
          a vendor; you just stop rewriting the rest of the app when you switch.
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

        <h3>Read the roadmap diagram left to right</h3>
        <ol>
          <li>
            <strong>Models → Prompts.</strong> A model without a prompt is a brain with no
            assignment. Prompts decide role, format, and constraints before the model generates.
          </li>
          <li>
            <strong>Prompts → Chains.</strong> Real features are rarely one prompt. Chains connect
            prompt → model → parser, or translate → summarize, so you invoke the pipeline once.
          </li>
          <li>
            <strong>Chains → Indexes.</strong> When the answer depends on private documents, a chain
            grows a retrieval step: search the index, then prompt the model with the hits.
          </li>
          <li>
            <strong>Indexes → Memory.</strong> Document knowledge is not the same as conversation
            knowledge. Memory carries what <em>this user</em> already said.
          </li>
          <li>
            <strong>Memory → Agents.</strong> Some questions need actions, not just text: look up a
            temperature, run a calculator, query an API. Agents loop over reasoning and tool calls.
          </li>
        </ol>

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
        <p>
          <strong>Intuition:</strong> your app should not care which data center produced the next
          token. It should call <code>model.invoke(...)</code> and read a predictable result. The
          Models component is that adapter.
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
          code={`# Classification: Standalone — API Required
# Install:
# python -m pip install langchain-openai langchain-anthropic
# Requires: OPENAI_API_KEY or the provider key named in the lesson.

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# ChatOpenAI / ChatAnthropic read API keys from the environment.
# Never paste a live key into this file.
# model = ChatOpenAI(model="gpt-4o-mini")
model = ChatAnthropic(model="claude-3-5-sonnet-20241022")

# invoke() sends the input to the provider and waits for a full reply.
# For chat models the return value is a message object, not a bare string.
result = model.invoke("Explain RAG in one paragraph.")

# .content is the assistant's text. The object also carries metadata
# such as token usage, which you can inspect while debugging cost.
print(result.content)
# Conceptual output:
# "RAG (retrieval-augmented generation) retrieves relevant documents..."`}
          classification="Standalone — API Required"
        />

        <h3>Dry run: one model call</h3>
        <ol>
          <li>
            Constructing <code>ChatAnthropic(model=...)</code> stores configuration. No tokens are
            billed yet.
          </li>
          <li>
            <code>invoke(&quot;Explain RAG in one paragraph.&quot;)</code> sends a chat request. The
            string is treated as a human message.
          </li>
          <li>
            <code>result</code> is an <code>AIMessage</code>. Printing <code>result</code> itself
            shows the object; printing <code>result.content</code> shows the paragraph you wanted.
          </li>
        </ol>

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
        <p>
          Keep these two families separate in your head. A chat model writes sentences. An embedding
          model writes lists of numbers used for search. Using a chat model to &quot;embed&quot; by
          asking it to print a vector is the wrong tool.
        </p>
      </Section>

      <Section id="prompts" title="2. Prompts">
        <p>
          <strong>Prompts</strong> are the instructions and context you send to a model. Outputs are
          highly sensitive to phrasing—&quot;academic tone&quot; versus &quot;fun tone&quot; can
          change the entire response.
        </p>
        <p>
          <strong>Intuition:</strong> the model does not know your product rules unless you write
          them down in the request. A prompt is that written assignment. Templates exist so the
          assignment stays stable while user data changes.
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
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import ChatPromptTemplate

# from_messages: each tuple is (role, template_string).
# "system" sets standing rules. "human" is the current user turn.
# {ticket_text} is filled at invoke time.
template = ChatPromptTemplate.from_messages([
    ("system", "Classify support tickets into: Billing Issue, Technical Problem, General Inquiry."),
    ("human", "Ticket: {ticket_text}"),
])

# The pipe | means: fill the template, then send the result to the model.
chain = template | model

# invoke receives a dict whose keys match the placeholders.
chain.invoke({"ticket_text": "I was charged twice for my subscription."})
# Conceptual filled prompt:
#   system: Classify support tickets into: Billing Issue, ...
#   human:  Ticket: I was charged twice for my subscription.
# Conceptual model output: "Billing Issue"`}
          classification="Continuation"
        />

        <h3>Dry run: classifying one ticket</h3>
        <ol>
          <li>
            The dict <code>{'{"ticket_text": "I was charged twice..."}'}</code> enters the chain.
          </li>
          <li>
            The template substitutes <code>ticket_text</code> and produces two messages.
          </li>
          <li>
            The model reads the allowed labels in the system message and the ticket in the human
            message, then returns a short label.
          </li>
        </ol>
        <p>
          Few-shot prompting, in the fuller sense, would also include example tickets and their
          correct labels inside the prompt. The sketch above is the zero-shot cousin: instructions
          without worked examples. Both still belong to the Prompts component because the lever is
          the text you send, not a retrained model.
        </p>
      </Section>

      <Section id="chains" title="3. Chains">
        <p>
          LangChain is named after <strong>Chains</strong>: pipelines that link components so one
          stage’s output automatically feeds the next—without manual string passing and re-invokes.
        </p>
        <p>
          <strong>Intuition:</strong> without a chain you write <code>a = step1(x)</code>, then{' '}
          <code>b = step2(a)</code>, then unpack message objects by hand. A chain is that sequence
          declared once. LCEL uses the pipe operator <code>|</code> for the same idea as a Unix
          pipeline.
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

        <h3>Read the sequential-chain diagram arrow by arrow</h3>
        <ol>
          <li>
            <strong>English text → LLM: translate.</strong> The first model call receives the essay
            and must return Hindi, not a summary. The prompt for this step should say
            &quot;translate,&quot; nothing else.
          </li>
          <li>
            <strong>LLM: translate → LLM: summarize.</strong> The Hindi string becomes the input of
            the second call. If you skip a parser, you may accidentally pass a message object
            instead of text.
          </li>
          <li>
            <strong>LLM: summarize → Hindi summary.</strong> The second prompt asks for under 100
            words. The chain&apos;s final value is that short Hindi summary.
          </li>
        </ol>

        <CodeBlock
          title="LCEL sequential chain"
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

translate_prompt = ChatPromptTemplate.from_template(
    "Translate the following English text to Hindi:\\n\\n{text}"
)
summarize_prompt = ChatPromptTemplate.from_template(
    "Summarize the following text in under 100 words:\\n\\n{text}"
)

sequential = (
    {"text": lambda x: x["english"]}   # pull english field into {text}
    | translate_prompt                 # fill the translation prompt
    | model                            # first LLM call → AIMessage
    | StrOutputParser()                # AIMessage → Hindi string
    | (lambda hindi: {"text": hindi})  # wrap string for the next prompt
    | summarize_prompt
    | model                            # second LLM call
    | StrOutputParser()                # final Hindi summary string
)

# Conceptual dry run:
# input:  {"english": "Linear regression assumes..."}
# after translate parser: "लीनियर रिग्रेशन यह मानता है..."
# after summarize parser: a <100 word Hindi summary`}
          classification="Continuation"
        />

        <h3>Why each adapter exists</h3>
        <ul>
          <li>
            <code>lambda x: x[&quot;english&quot;]</code> maps the caller&apos;s dict onto the
            placeholder name <code>text</code>.
          </li>
          <li>
            <code>StrOutputParser()</code> is required between model and the next Python function
            because chat models return message objects.
          </li>
          <li>
            <code>lambda hindi: {'{"text": hindi}'}</code> rebuilds a dict because{' '}
            <code>summarize_prompt</code> expects a mapping of placeholder names, not a bare string
            in this particular wiring.
          </li>
        </ul>
      </Section>

      <Section id="indexes" title="4. Indexes">
        <p>
          <strong>Indexes</strong> connect your app to external knowledge—PDFs, websites, company
          databases—so you can answer questions ChatGPT was never trained on (for example your leave
          policy or internal API docs). This is the conceptual home of <strong>RAG</strong>{' '}
          (retrieval-augmented generation).
        </p>
        <p>
          <strong>Intuition:</strong> the model&apos;s training data is frozen and public. Your leave
          policy is neither. An index is how you fetch the relevant private paragraphs at question
          time and place them in the prompt. RAG means: retrieve, then generate.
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
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnablePassthrough

rag_prompt = ChatPromptTemplate.from_template(
    "Context:\\n{context}\\n\\nQuestion: {question}"
)

def join_docs(docs):
    # docs is a list of Document objects from the retriever.
    # page_content is the chunk text. Join with newlines for the prompt.
    return "\\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | join_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | model
    | StrOutputParser()
)

# Dry run for question = "How many casual leaves do I get?"
# retriever.invoke(question) → [Document(page_content="Casual leave: 12 days..."), ...]
# join_docs(...) → "Casual leave: 12 days...\\nSick leave: ..."
# rag_prompt fills Context and Question
# model answers from that context; parser returns a plain string`}
          classification="Continuation"
        />

        <h3>Dry run: leave-policy question</h3>
        <ol>
          <li>
            The user string is both the retriever query and, via{' '}
            <code>RunnablePassthrough()</code>, the <code>question</code> field.
          </li>
          <li>
            The retriever returns the top chunks from the wiki index—not the final English answer.
          </li>
          <li>
            <code>join_docs</code> turns those chunks into the <code>context</code> string.
          </li>
          <li>
            The model is instructed, by the filled prompt, to answer the question using that
            context.
          </li>
        </ol>
      </Section>

      <Section id="memory" title="5. Memory">
        <p>
          LLM API calls are <strong>stateless</strong>. Each request is independent—the model does not
          remember the previous message unless you send history again.
        </p>
        <p>
          <strong>Intuition:</strong> the provider does not keep a conversation session for your
          Python process unless you use a special stateful API. The usual chat-completions call is a
          pure function: messages in, reply out. If &quot;he&quot; appeared in the previous turn,
          that previous turn must be in the next request.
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
          code={`# Classification: Continuation
# Setup: this excerpt continues an earlier lesson example or shows one detail.
# Install:
# python -m pip install langchain-core

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# history is the conversation notebook. It starts with standing instructions.
history = [SystemMessage(content="You are a helpful assistant.")]

def chat(user_text: str) -> str:
    # Record what the human just said, with a role label.
    history.append(HumanMessage(content=user_text))
    # Send the ENTIRE notebook, not only the latest sentence.
    reply = model.invoke(history)
    # Record the assistant turn so the next call can see it.
    history.append(AIMessage(content=reply.content))
    return reply.content

chat("Who is Narendra Modi?")
# history now: [System, Human("Who is Narendra Modi?"), AI("...")]

chat("How old is he?")
# model sees prior Q&A in history, so "he" can resolve to Narendra Modi`}
          classification="Continuation"
        />

        <h3>Dry run: two turns</h3>
        <ol>
          <li>
            First <code>chat</code> call: history becomes system + human question. The model
            answers. The AI message is appended.
          </li>
          <li>
            Second call: the new human message is &quot;How old is he?&quot; but{' '}
            <code>invoke(history)</code> still includes the first question and answer.
          </li>
          <li>
            If you had called <code>model.invoke(&quot;How old is he?&quot;)</code> alone, the model
            would guess or ask who &quot;he&quot; is.
          </li>
        </ol>
        <p>
          The classic class names in the table still appear in tutorials and older code. Modern
          LangChain often keeps an explicit message list, as in this snippet, or uses runnable
          history wrappers. The underlying requirement does not change: send the relevant past
          turns again.
        </p>
      </Section>

      <Section id="agents" title="6. Agents">
        <p>
          Think of agents as <strong>chatbots with superpowers</strong>. A regular chatbot understands
          text and replies. An <strong>AI agent</strong> can reason about a goal and{' '}
          <strong>take actions</strong> using tools—calculators, weather APIs, booking systems.
        </p>
        <p>
          <strong>Intuition:</strong> a chat model cannot know today&apos;s Delhi temperature unless
          that fact is in the prompt or the model is allowed to call a weather tool. An agent is the
          loop that lets the model request a tool, read the tool result, and then answer.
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

        <h3>Read the agent diagram arrow by arrow</h3>
        <ol>
          <li>
            <strong>Reason: need Delhi temp.</strong> The model sees the user question and notices a
            missing fact: today&apos;s temperature. It should not invent 25.
          </li>
          <li>
            <strong>Tool: Weather API.</strong> The model emits a structured tool call, conceptually{' '}
            <code>get_temperature(city=&quot;Delhi&quot;)</code>. Your runtime executes the Python
            function and returns 25.0.
          </li>
          <li>
            <strong>25°C → × 3.</strong> With the tool result in context, the model may call{' '}
            <code>multiply(25, 3)</code> or compute directly, depending on how you instructed it.
          </li>
          <li>
            <strong>Reply: 75.</strong> When no more tools are needed, the model produces the final
            natural-language answer.
          </li>
        </ol>

        <CodeBlock
          title="Tool definitions (modern LangChain shape)"
          code={`# Classification: Standalone — Offline
# Install:
# python -m pip install langchain-core

from langchain_core.tools import tool

@tool
def get_temperature(city: str) -> float:
    """Return current temperature in Celsius for a city."""
    # The docstring is not decoration. LangChain uses it, plus the type
    # hints, to describe the tool to the model.
    # Call a real weather API in production
    return 25.0 if city.lower() == "delhi" else 20.0

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

# After decoration, get_temperature is a Tool object, not a plain function.
# Conceptual schema shown to the model:
#   name: get_temperature
#   args: {"city": "string"}
#   description: Return current temperature in Celsius for a city.

# Agents bind tools to a model and loop until the model produces a final answer.`}
          classification="Standalone — Offline"
        />

        <Callout type="tip" title="Where to go next">
          The <strong>Models</strong> and <strong>Prompts</strong> pages next in this curriculum walk
          through provider setup and template patterns with full code demos from the CampusX playlist.
        </Callout>
      </Section>

      <Section id="misconceptions" title="Misconceptions about the six components">
        <ul>
          <li>
            <strong>&quot;I must use all six components in every app.&quot;</strong> A one-shot
            summarizer may need only Models + Prompts. Add Indexes when private data appears. Add
            Memory when follow-ups appear. Add Agents when tools appear.
          </li>
          <li>
            <strong>&quot;Chains and Agents are the same.&quot;</strong> A chain follows a path you
            declared. An agent lets the model choose the next tool at runtime.
          </li>
          <li>
            <strong>&quot;Memory means the model was fine-tuned on this user.&quot;</strong> Memory
            means your app resends history. Weights stay unchanged.
          </li>
          <li>
            <strong>&quot;Indexes replace the LLM.&quot;</strong> Indexes fetch evidence. The LLM
            still writes the answer.
          </li>
          <li>
            <strong>&quot;A prompt is just the user&apos;s last sentence.&quot;</strong> System
            rules, examples, retrieved context, and history are all part of the prompt the model
            actually sees.
          </li>
        </ul>
      </Section>

      <Section id="troubleshooting" title="Troubleshooting with the component map">
        <ul>
          <li>
            <strong>Wrong vendor errors after a swap.</strong> You changed Models. Check package
            install, environment variable name, and model id string. Keep <code>.invoke()</code> and{' '}
            <code>.content</code> as your test.
          </li>
          <li>
            <strong>Tone is inconsistent across endpoints.</strong> You have a Prompts problem.
            Centralize templates instead of concatenating strings in each route.
          </li>
          <li>
            <strong>The bot answers from general knowledge about your leave policy.</strong> You
            skipped Indexes / RAG. Retrieve wiki chunks into the prompt.
          </li>
          <li>
            <strong>Follow-up questions fail.</strong> You have a Memory problem. Log the message
            list you actually send on turn 2.
          </li>
          <li>
            <strong>The bot invents today&apos;s temperature.</strong> You need Agents / tools, and
            a prompt that forbids guessing live data.
          </li>
        </ul>
      </Section>

      <Section id="exercises" title="Exercises">
        <Callout type="exercise" title="Exercise 1 — Name the missing component">
          A demo chatbot answers &quot;What is our refund window?&quot; with a plausible 30-day
          policy that is not in any company document. Which component is missing, and what should
          happen at question time?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> Indexes (RAG) are missing. At question time a
          retriever should fetch the refund-policy chunks, those chunks should be placed in the
          prompt as context, and the model should be told to answer from that context. The Models
          component is already present; the failure is ungrounded generation.
        </p>

        <Callout type="exercise" title="Exercise 2 — Sequential chain dry run">
          Input is a 1,000-word English essay. Using the sequential-chain diagram, what is the
          output of step 1, and what bug appears if you forget <code>StrOutputParser()</code> before
          the summarize prompt?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> Step 1 should output Hindi text. If you skip the
          parser, step 2 may receive an <code>AIMessage</code> object instead of a string. The
          summarize prompt then cannot fill <code>{'{text}'}</code> correctly, and the chain fails
          or stringifies the object instead of summarizing the translation.
        </p>

        <Callout type="exercise" title="Exercise 3 — Memory versus tools">
          User turn 1: &quot;Who is Narendra Modi?&quot; Turn 2: &quot;How old is he?&quot; Turn 3:
          &quot;Multiply today&apos;s Delhi temperature by 3.&quot; Which turns need Memory, and
          which need Agents?
        </Callout>
        <p>
          <strong>Solution explanation.</strong> Turn 2 needs Memory so &quot;he&quot; refers to the
          person discussed in turn 1. Turn 3 needs Agents (or at least a tool call) because
          today&apos;s temperature is live external data. Memory alone cannot invent a weather
          reading, and a weather tool alone cannot resolve &quot;he&quot; from a previous turn.
        </p>
      </Section>

      <DocPager path="/components" />
    </>
  )
}
